#import <Foundation/Foundation.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#import <libproc.h>
#import <mach/mach.h>
#import <sys/resource.h>
#import <sys/sysctl.h>
#import <time.h>
#import <unistd.h>

static NSSet<NSString *> *ProcessRoles(void) {
    static NSSet<NSString *> *roles;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        roles = [NSSet setWithArray:@[
            @"app", @"capture_helper", @"helper", @"ollama", @"resource_monitor",
            @"sidecar", @"webview", @"whisper"
        ]];
    });
    return roles;
}

static uint64_t MonotonicNanos(void) {
    struct timespec value = {0};
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (uint64_t)value.tv_sec * NSEC_PER_SEC + (uint64_t)value.tv_nsec;
}

static NSDictionary *ProcessInfo(pid_t pid) {
    struct proc_bsdinfo bsd = {0};
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &bsd, sizeof(bsd)) != sizeof(bsd)) {
        return nil;
    }
    struct rusage_info_v2 usage = {0};
    if (proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&usage) != 0) {
        return nil;
    }
    char name[PROC_PIDPATHINFO_MAXSIZE] = {0};
    if (proc_name(pid, name, sizeof(name)) <= 0) {
        return nil;
    }
    return @{
        @"pid": @(pid),
        @"ppid": @(bsd.pbi_ppid),
        @"start_time_unix_s": @(bsd.pbi_start_tvsec),
        @"executable": [NSString stringWithUTF8String:name],
        @"cpu_time_ns": @(usage.ri_user_time + usage.ri_system_time),
        @"rss_bytes": @(usage.ri_resident_size),
    };
}

static NSArray<NSDictionary *> *AllProcesses(void) {
    int capacity = proc_listallpids(NULL, 0);
    if (capacity <= 0) return @[];
    NSMutableData *storage = [NSMutableData dataWithLength:
        (NSUInteger)(capacity + 32) * sizeof(pid_t)];
    int count = proc_listallpids(storage.mutableBytes, (int)storage.length);
    if (count <= 0) return @[];
    pid_t *pids = storage.mutableBytes;
    NSMutableArray<NSDictionary *> *rows = [NSMutableArray arrayWithCapacity:(NSUInteger)count];
    for (int index = 0; index < count; index++) {
        if (pids[index] <= 1) continue;
        NSDictionary *row = ProcessInfo(pids[index]);
        if (row != nil) [rows addObject:row];
    }
    return rows;
}

static NSDictionary *InvalidOwnership(NSArray<NSString *> *reasons) {
    return @{
        @"process_tree_measurement_available": @NO,
        @"process_tree_complete": @NO,
        @"process_tree_cpu_percent": NSNull.null,
        @"process_tree_rss_bytes": NSNull.null,
        @"process_tree_peak_rss_bytes": NSNull.null,
        @"process_count": NSNull.null,
        @"owned_processes": @[],
        @"ownership_invalid_reasons": reasons,
        @"invalid_reason": [reasons componentsJoinedByString:@","],
    };
}

static NSDictionary *OwnedProcessSample(NSString *path) {
    static NSMutableDictionary<NSString *, NSNumber *> *previousCPU;
    static uint64_t previousTime;
    static uint64_t peakRSS;
    if (previousCPU == nil) previousCPU = [NSMutableDictionary dictionary];

    if (path.length == 0) {
        return InvalidOwnership(@[@"ownership_manifest_missing"]);
    }
    NSData *data = [NSData dataWithContentsOfFile:path];
    if (data == nil) return InvalidOwnership(@[@"ownership_manifest_unreadable"]);
    NSError *jsonError = nil;
    id decoded = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonError];
    if (![decoded isKindOfClass:NSDictionary.class]) {
        return InvalidOwnership(@[@"ownership_manifest_not_object"]);
    }
    NSDictionary *manifest = decoded;
    if (![manifest[@"schema_version"] isEqual:@1]
        || ![manifest[@"owner_id"] isKindOfClass:NSString.class]
        || ![manifest[@"generation"] isKindOfClass:NSNumber.class]
        || ![manifest[@"processes"] isKindOfClass:NSArray.class]) {
        return InvalidOwnership(@[@"ownership_manifest_schema_invalid"]);
    }

    NSArray<NSDictionary *> *rows = AllProcesses();
    NSMutableDictionary<NSNumber *, NSDictionary *> *rowsByPID = [NSMutableDictionary dictionary];
    for (NSDictionary *row in rows) rowsByPID[row[@"pid"]] = row;
    NSMutableDictionary<NSString *, NSDictionary *> *members = [NSMutableDictionary dictionary];
    NSMutableDictionary<NSNumber *, NSDictionary *> *activeByPID = [NSMutableDictionary dictionary];
    NSMutableArray<NSString *> *errors = [NSMutableArray array];
    for (id rawMember in manifest[@"processes"]) {
        if (![rawMember isKindOfClass:NSDictionary.class]) {
            [errors addObject:@"ownership_manifest_member_not_object"];
            continue;
        }
        NSDictionary *member = rawMember;
        NSString *instance = member[@"instance_id"];
        NSNumber *pid = member[@"pid"];
        NSString *role = member[@"role"];
        NSString *tracking = member[@"tracking"];
        NSString *state = member[@"state"];
        NSString *executable = member[@"executable"];
        NSNumber *start = member[@"start_time_unix_s"];
        if (![instance isKindOfClass:NSString.class] || instance.length == 0
            || members[instance] != nil
            || ![pid isKindOfClass:NSNumber.class] || pid.intValue <= 1
            || ![ProcessRoles() containsObject:role]
            || ![tracking isKindOfClass:NSString.class]
            || ![@[@"descendant", @"explicit"] containsObject:tracking]
            || ![state isKindOfClass:NSString.class]
            || ![@[@"running", @"exited"] containsObject:state]
            || ![executable isKindOfClass:NSString.class] || executable.length == 0
            || ![start isKindOfClass:NSNumber.class] || start.longLongValue < 1) {
            [errors addObject:@"ownership_manifest_member_invalid"];
            continue;
        }
        members[instance] = member;
        if ([state isEqualToString:@"running"]) {
            if (activeByPID[pid] != nil) {
                [errors addObject:[NSString stringWithFormat:
                    @"ownership_manifest_active_pid_duplicate:%@", pid]];
            }
            activeByPID[pid] = member;
        } else if (![member[@"exit_epoch_ms"] isKindOfClass:NSNumber.class]
                   || ![member[@"exit_status"] isKindOfClass:NSString.class]) {
            [errors addObject:[NSString stringWithFormat:
                @"ownership_manifest_exit_invalid:%@", instance]];
        }
    }
    if (activeByPID.count == 0) {
        [errors addObject:@"ownership_manifest_has_no_running_process"];
    }

    uint64_t now = MonotonicNanos();
    BOOL hadPreviousTime = previousTime > 0;
    uint64_t rss = 0;
    double cpuPercent = 0.0;
    NSMutableArray<NSDictionary *> *owned = [NSMutableArray array];
    NSMutableDictionary<NSString *, NSNumber *> *nextCPU = [NSMutableDictionary dictionary];
    for (NSNumber *pid in activeByPID) {
        NSDictionary *member = activeByPID[pid];
        NSString *instance = member[@"instance_id"];
        NSDictionary *row = rowsByPID[pid];
        if (row == nil) {
            [errors addObject:[NSString stringWithFormat:
                @"owned_process_missing:%@:%@", instance, pid]];
            continue;
        }
        if (llabs([row[@"start_time_unix_s"] longLongValue]
                  - [member[@"start_time_unix_s"] longLongValue]) > 1) {
            [errors addObject:[NSString stringWithFormat:
                @"owned_process_identity_mismatch:%@:%@", instance, pid]];
            continue;
        }
        if (![row[@"executable"] isEqualToString:member[@"executable"]]) {
            [errors addObject:[NSString stringWithFormat:
                @"owned_process_executable_mismatch:%@:%@", instance, pid]];
            continue;
        }
        NSString *parentID = member[@"parent_instance_id"];
        if ([member[@"tracking"] isEqualToString:@"descendant"] && parentID != nil
            && parentID != (id)NSNull.null) {
            NSDictionary *parent = members[parentID];
            if (![parent[@"state"] isEqualToString:@"running"]) {
                [errors addObject:[NSString stringWithFormat:
                    @"owned_process_live_parent_missing:%@:%@", instance, parentID]];
            } else if (![row[@"ppid"] isEqual:parent[@"pid"]]) {
                [errors addObject:[NSString stringWithFormat:
                    @"owned_process_reparented:%@:%@:%@!=%@",
                    instance, pid, row[@"ppid"], parent[@"pid"]]];
            }
        }
        uint64_t currentCPU = [row[@"cpu_time_ns"] unsignedLongLongValue];
        NSNumber *lastCPU = previousCPU[instance];
        if (lastCPU != nil && previousTime > 0 && now > previousTime
            && currentCPU >= lastCPU.unsignedLongLongValue) {
            cpuPercent += (currentCPU - lastCPU.unsignedLongLongValue)
                * 100.0 / (double)(now - previousTime);
        }
        nextCPU[instance] = @(currentCPU);
        rss += [row[@"rss_bytes"] unsignedLongLongValue];
        [owned addObject:@{
            @"instance_id": instance,
            @"pid": pid,
            @"ppid": row[@"ppid"],
            @"role": member[@"role"],
            @"executable": member[@"executable"],
            @"start_time_unix_s": member[@"start_time_unix_s"],
            @"rss_bytes": row[@"rss_bytes"],
            @"cpu_time_ns": row[@"cpu_time_ns"],
        }];
    }

    for (NSDictionary *row in rows) {
        NSDictionary *parent = activeByPID[row[@"ppid"]];
        if (parent != nil && activeByPID[row[@"pid"]] == nil) {
            [errors addObject:[NSString stringWithFormat:
                @"undeclared_owned_descendant:%@:%@:%@",
                row[@"pid"], row[@"ppid"], row[@"executable"]]];
        }
    }
    for (NSDictionary *member in members.allValues) {
        if (![member[@"state"] isEqualToString:@"exited"]) continue;
        NSDictionary *row = rowsByPID[member[@"pid"]];
        if (row != nil && llabs([row[@"start_time_unix_s"] longLongValue]
                                - [member[@"start_time_unix_s"] longLongValue]) <= 1) {
            [errors addObject:[NSString stringWithFormat:
                @"owned_process_marked_exited_but_running:%@:%@",
                member[@"instance_id"], member[@"pid"]]];
        }
    }
    previousCPU = nextCPU;
    previousTime = now;
    if (errors.count > 0) {
        [previousCPU removeAllObjects];
        previousTime = 0;
        return InvalidOwnership(errors);
    }
    peakRSS = MAX(peakRSS, rss);
    return @{
        @"process_tree_measurement_available": @YES,
        @"process_tree_complete": @YES,
        @"process_tree_cpu_percent": hadPreviousTime ? @(cpuPercent) : NSNull.null,
        @"process_tree_rss_bytes": @(rss),
        @"process_tree_peak_rss_bytes": @(peakRSS),
        @"process_count": @(owned.count),
        @"owned_processes": owned,
        @"ownership_owner_id": manifest[@"owner_id"],
        @"ownership_generation": manifest[@"generation"],
        @"ownership_invalid_reasons": @[],
        @"invalid_reason": NSNull.null,
    };
}

static NSString *PowerSource(void) {
    CFTypeRef info = IOPSCopyPowerSourcesInfo();
    if (info == NULL) return @"unknown";
    CFArrayRef sources = IOPSCopyPowerSourcesList(info);
    NSString *result = @"unknown";
    if (sources != NULL) {
        CFIndex count = CFArrayGetCount(sources);
        for (CFIndex index = 0; index < count; index++) {
            CFTypeRef source = CFArrayGetValueAtIndex(sources, index);
            CFDictionaryRef raw = IOPSGetPowerSourceDescription(info, source);
            if (raw == NULL) continue;
            NSDictionary *description = (__bridge NSDictionary *)raw;
            NSString *state = description[[NSString stringWithUTF8String:kIOPSPowerSourceStateKey]];
            if (state != nil) {
                result = [state isEqualToString:[NSString stringWithUTF8String:kIOPSACPowerValue]]
                    ? @"ac" : @"battery";
                break;
            }
        }
        CFRelease(sources);
    }
    CFRelease(info);
    return result;
}

static NSNumber *AvailableMemory(void) {
    vm_statistics64_data_t stats = {0};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    kern_return_t status = host_statistics64(
        mach_host_self(), HOST_VM_INFO64, (host_info64_t)&stats, &count);
    if (status != KERN_SUCCESS) return nil;
    uint64_t pages = (uint64_t)stats.free_count
        + (uint64_t)stats.inactive_count
        + (uint64_t)stats.speculative_count;
    return @(pages * (uint64_t)vm_kernel_page_size);
}

static NSNumber *SwapBytes(void) {
    struct xsw_usage usage = {0};
    size_t size = sizeof(usage);
    if (sysctlbyname("vm.swapusage", &usage, &size, NULL, 0) != 0) return nil;
    return @((uint64_t)usage.xsu_used);
}

static NSString *ThermalState(void) {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal: return @"nominal";
        case NSProcessInfoThermalStateFair: return @"fair";
        case NSProcessInfoThermalStateSerious: return @"serious";
        case NSProcessInfoThermalStateCritical: return @"critical";
    }
    return @"critical";
}

static NSString *MemoryPressureLevel(NSNumber *available, unsigned long long physical,
                                     unsigned long systemPressure) {
    double ratio = available != nil && physical > 0
        ? available.unsignedLongLongValue / (double)physical : 1.0;
    if (ratio < 0.05 || (systemPressure & DISPATCH_MEMORYPRESSURE_CRITICAL)) return @"critical";
    if (ratio < 0.10 || (systemPressure & DISPATCH_MEMORYPRESSURE_WARN)) return @"warning";
    return (available != nil && physical > 0) || (systemPressure & DISPATCH_MEMORYPRESSURE_NORMAL)
        ? @"normal" : @"unknown";
}

static void EmitResourceSample(unsigned long systemPressure, NSString *ownershipManifest) {
    @autoreleasepool {
        unsigned long long physical = NSProcessInfo.processInfo.physicalMemory;
        NSNumber *available = AvailableMemory();
        NSString *pressure = MemoryPressureLevel(available, physical, systemPressure);
        NSDictionary *sample = @{
            @"schema_version": @1,
            @"timestamp_ms": @((unsigned long long)(
                [NSDate.date timeIntervalSince1970] * 1000.0)),
            @"platform": @"macos",
            @"thermal_state": ThermalState(),
            @"thermal_measurement_available": @YES,
            @"low_power_mode": @(NSProcessInfo.processInfo.lowPowerModeEnabled),
            @"power_source": PowerSource(),
            @"memory_pressure": pressure,
            @"available_physical_memory": available ?: NSNull.null,
            @"physical_memory": @(physical),
            @"swap_bytes": SwapBytes() ?: NSNull.null,
        };
        NSMutableDictionary *complete = [sample mutableCopy];
        [complete addEntriesFromDictionary:OwnedProcessSample(ownershipManifest)];
        NSData *json = [NSJSONSerialization dataWithJSONObject:complete options:0 error:nil];
        if (json != nil) {
            fwrite(json.bytes, 1, json.length, stdout);
            fputc('\n', stdout);
            fflush(stdout);
        }
    }
}

int main(int argc, const char *argv[]) {
    NSString *ownershipManifest = nil;
    if (argc == 3 && strcmp(argv[1], "--ownership-manifest") == 0) {
        ownershipManifest = [NSString stringWithUTF8String:argv[2]];
    } else if (argc != 1) {
        fputs("usage: resource-monitor [--ownership-manifest PATH]\n", stderr);
        return 2;
    }

    dispatch_queue_t queue = dispatch_get_main_queue();
    __block unsigned long systemPressure = 0;
    dispatch_source_t pressure = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
        DISPATCH_MEMORYPRESSURE_CRITICAL, queue);
    __attribute__((objc_precise_lifetime)) dispatch_source_t timer =
        dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue);
    if (timer == nil) return 1;
    if (pressure != nil) {
        dispatch_source_set_event_handler(pressure, ^{
            systemPressure = dispatch_source_get_data(pressure);
            EmitResourceSample(systemPressure, ownershipManifest);
        });
        dispatch_resume(pressure);
    }
    dispatch_source_set_timer(timer, DISPATCH_TIME_NOW, NSEC_PER_SEC, 50 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer, ^{ EmitResourceSample(systemPressure, ownershipManifest); });
    dispatch_resume(timer);
    dispatch_main();
}
