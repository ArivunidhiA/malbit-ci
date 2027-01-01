/* Production startup observer, extracted from the independently reviewed
 * Ollama kernel observer. Read-only: no connect, send, signal or wait here.
 * A stable sample is not lifetime containment or original Child custody. */
#define _DARWIN_C_SOURCE 1
#include <libproc.h>
#include <unistd.h>
#include <sys/proc.h>
#include <sys/proc_info.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <netinet/tcp_fsm.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>

/* The kernel records the process that connected this Unix socket. Both
 * legitimate roles are direct children, even before their Child handles are
 * published. Reject unrelated peers before the broker allocates a worker.
 * Rust still authorizes the exact original Child before any vendor traffic. */
int malbit_owned_ollama_unix_peer_pid(int fd, int *out) {
    if (fd < 0 || !out) return -1;
    pid_t pid = 0;
    socklen_t length = sizeof(pid);
    uid_t uid = (uid_t)-1;
    gid_t gid = (gid_t)-1;
    if (getsockopt(fd, SOL_LOCAL, LOCAL_PEERPID, &pid, &length) != 0
        || length != sizeof(pid) || pid <= 0
        || getpeereid(fd, &uid, &gid) != 0 || uid != geteuid()) return -1;
    struct proc_bsdinfo peer;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &peer, sizeof(peer)) != (int)sizeof(peer)
        || peer.pbi_pid != (uint32_t)pid || peer.pbi_ppid != (uint32_t)getpid()
        || peer.pbi_status == SZOMB || (peer.pbi_flags & PROC_FLAG_INEXIT)) return -1;
    *out = (int)pid;
    return 1;
}

/* Exact kernel-owned TCP listener on loopback, not a JSON/log PID assertion. */
int malbit_owned_ollama_listener_owned(int pid, uint16_t port) {
    struct proc_fdinfo fds[4096];
    int n = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, fds, sizeof(fds));
    if (n <= 0 || n % (int)sizeof(fds[0]) || n >= (int)sizeof(fds)) return -1;
    int matches = 0;
    for (int i = 0; i < n / (int)sizeof(fds[0]); ++i) {
        if (fds[i].proc_fdtype != PROX_FDTYPE_SOCKET) continue;
        struct socket_fdinfo s;
        int got = proc_pidfdinfo(pid, fds[i].proc_fd, PROC_PIDFDSOCKETINFO, &s, sizeof(s));
        if (got != sizeof(s)) return -1;
        if (s.psi.soi_kind != SOCKINFO_TCP || s.psi.soi_family != AF_INET) continue;
        struct tcp_sockinfo *tcp = &s.psi.soi_proto.pri_tcp;
        if (tcp->tcpsi_state != TCPS_LISTEN) continue;
        if (ntohs((uint16_t)tcp->tcpsi_ini.insi_lport) != port) continue;
        if (tcp->tcpsi_ini.insi_laddr.ina_46.i46a_addr4.s_addr != htonl(INADDR_LOOPBACK)) return -1;
        ++matches;
    }
    return matches == 1 ? 1 : 0;
}

int malbit_owned_ollama_pid_path(int pid, const char *expected) {
    char path[PROC_PIDPATHINFO_MAXSIZE];
    int n = proc_pidpath(pid, path, sizeof(path));
    if (n <= 0 || n >= (int)sizeof(path)) return -1;
    return strcmp(path, expected) == 0 ? 1 : 0;
}

/* Bounded descendant-group snapshot; no signalling, waiting or authority from logs. */
int malbit_owned_ollama_group_members(int pgid, int *out, int capacity) {
    if (capacity <= 0 || capacity > 4096) return -1;
    errno = 0;
    /* Apple's libproc convenience wrapper returns PID COUNT (unlike
       proc_listpids, which returns bytes). Do not divide this return again. */
    int count = proc_listpgrppids(pgid, out, capacity * sizeof(int));
    if (count < 0 || count >= capacity || (count == 0 && errno != 0)) return -1;
    return count;
}

/* Exact original identity including kernel birth time. out=[pid,pgid,sec,usec]. */
int malbit_owned_ollama_process_identity(int leader,const char *expected_executable,
                                  uint64_t *out,int capacity) {
    if(leader<=0 || !expected_executable || !out || capacity!=4) return -1;
    int group=getpgid(leader);
    if(group<0) return -1;
    if(group!=leader) return 0;
    int path=malbit_owned_ollama_pid_path(leader,expected_executable);
    if(path<0) return -1;
    if(path!=1) return 0;
    struct proc_bsdinfo info;
    int got=proc_pidinfo(leader,PROC_PIDTBSDINFO,0,&info,sizeof(info));
    if(got!=(int)sizeof(info)) return -1;
    if(info.pbi_pid!=(uint32_t)leader || info.pbi_pgid!=(uint32_t)leader
       || info.pbi_uid!=getuid() || info.pbi_start_tvsec==0
       || info.pbi_start_tvusec>=1000000 || (info.pbi_flags&PROC_FLAG_INEXIT)) return 0;
    path=malbit_owned_ollama_pid_path(leader,expected_executable);
    if(path<0) return -1;
    if(path!=1 || getpgid(leader)!=leader) return 0;
    out[0]=(uint64_t)leader;out[1]=(uint64_t)leader;
    out[2]=info.pbi_start_tvsec;out[3]=info.pbi_start_tvusec;
    return 1;
}

static int exact_established(const struct socket_fdinfo *s,uint32_t local,uint32_t remote,
                             uint16_t local_port,uint16_t remote_port) {
    if(s->psi.soi_kind!=SOCKINFO_TCP || s->psi.soi_family!=AF_INET
       || s->psi.soi_type!=SOCK_STREAM || s->psi.soi_so==0 || s->psi.soi_pcb==0) return 0;
    const struct tcp_sockinfo *tcp=&s->psi.soi_proto.pri_tcp;
    return tcp->tcpsi_state==TSI_S_ESTABLISHED
        && tcp->tcpsi_ini.insi_laddr.ina_46.i46a_addr4.s_addr==local
        && tcp->tcpsi_ini.insi_faddr.ina_46.i46a_addr4.s_addr==remote
        && ntohs((uint16_t)tcp->tcpsi_ini.insi_lport)==local_port
        && ntohs((uint16_t)tcp->tcpsi_ini.insi_fport)==remote_port;
}
static int same_socket_cookie(const struct socket_fdinfo *before,const struct socket_fdinfo *after) {
    return before->psi.soi_so==after->psi.soi_so && before->psi.soi_pcb==after->psi.soi_pcb
        && before->psi.soi_proto.pri_tcp.tcpsi_ini.insi_gencnt==after->psi.soi_proto.pri_tcp.tcpsi_ini.insi_gencnt;
}

/* Read-only proof for the caller's RETAINED connected IPv4 TCP descriptor.
 * No bind/connect/send/recv operation occurs here. A successful witness is:
 * [serverPID,PGID,birthSec,birthUsec,callerPID,clientFD,clientPort,serverPort,
 *  clientIPv4HostOrder,serverIPv4HostOrder,serverAcceptedFD,uniqueMatches]. */
int malbit_owned_ollama_connected_socket_owned(int leader,uint16_t server_port,
    const char *expected_executable,uint64_t birth_sec,uint64_t birth_usec,
    int client_fd,uint16_t client_port,uint64_t *out,int capacity) {
    if(leader<=0 || !expected_executable || client_fd<0 || !out || capacity!=12
       || server_port<=1024 || server_port==11434 || client_port<=1024
       || client_port==11434 || birth_sec==0 || birth_usec>=1000000) return -1;
    int type=0;socklen_t type_length=sizeof(type);
    if(getsockopt(client_fd,SOL_SOCKET,SO_TYPE,&type,&type_length)!=0
       || type_length!=sizeof(type)) return -1;
    if(type!=SOCK_STREAM) return 0;
    struct sockaddr_storage local_storage,remote_storage;
    socklen_t local_length=sizeof(local_storage),remote_length=sizeof(remote_storage);
    if(getsockname(client_fd,(struct sockaddr *)&local_storage,&local_length)!=0
       || getpeername(client_fd,(struct sockaddr *)&remote_storage,&remote_length)!=0) return -1;
    if(local_storage.ss_family!=AF_INET || remote_storage.ss_family!=AF_INET
       || local_length!=sizeof(struct sockaddr_in) || remote_length!=sizeof(struct sockaddr_in)) return 0;
    const struct sockaddr_in *local=(const struct sockaddr_in *)&local_storage;
    const struct sockaddr_in *remote=(const struct sockaddr_in *)&remote_storage;
    if(local->sin_addr.s_addr!=htonl(INADDR_LOOPBACK) || remote->sin_addr.s_addr!=htonl(INADDR_LOOPBACK)
       || ntohs(local->sin_port)!=client_port || ntohs(remote->sin_port)!=server_port) return 0;
    struct socket_fdinfo client_before,client_after,server_before={0},server_after;
    int got=proc_pidfdinfo(getpid(),client_fd,PROC_PIDFDSOCKETINFO,&client_before,sizeof(client_before));
    if(got!=(int)sizeof(client_before)) return -1;
    if(!exact_established(&client_before,local->sin_addr.s_addr,remote->sin_addr.s_addr,client_port,server_port)) return 0;
    uint64_t before[4],after[4];
    int identity=malbit_owned_ollama_process_identity(leader,expected_executable,before,4);
    if(identity!=1) return identity;
    if(before[2]!=birth_sec || before[3]!=birth_usec) return 0;
    struct proc_fdinfo fds[4096];
    int n=proc_pidinfo(leader,PROC_PIDLISTFDS,0,fds,sizeof(fds));
    if(n<=0 || n%(int)sizeof(fds[0]) || n>=(int)sizeof(fds)) return -1;
    int matches=0,accepted_fd=-1;
    for(int i=0;i<n/(int)sizeof(fds[0]);++i) {
        if(fds[i].proc_fdtype!=PROX_FDTYPE_SOCKET) continue;
        struct socket_fdinfo s;
        int got=proc_pidfdinfo(leader,fds[i].proc_fd,PROC_PIDFDSOCKETINFO,&s,sizeof(s));
        if(got!=(int)sizeof(s)) return -1;
        if(s.psi.soi_kind!=SOCKINFO_TCP || s.psi.soi_family!=AF_INET) continue;
        if(exact_established(&s,remote->sin_addr.s_addr,local->sin_addr.s_addr,server_port,client_port)) {
            ++matches;accepted_fd=fds[i].proc_fd;server_before=s;
        }
    }
    identity=malbit_owned_ollama_process_identity(leader,expected_executable,after,4);
    if(identity!=1) return identity;
    if(memcmp(before,after,sizeof(before))!=0 || matches>1) return 0;
    got=proc_pidfdinfo(getpid(),client_fd,PROC_PIDFDSOCKETINFO,&client_after,sizeof(client_after));
    if(got!=(int)sizeof(client_after)) return -1;
    /* PENDING=2 is distinct from DENY=0 and ERROR=-1. A delayed accept may be
       observed only with the same original listener, identity and retained
       established client socket. No [omitted] bytes have been sent. */
    if(matches==0) {
        if(!exact_established(&client_after,local->sin_addr.s_addr,remote->sin_addr.s_addr,client_port,server_port)
           || !same_socket_cookie(&client_before,&client_after)) return 0;
        int listener=malbit_owned_ollama_listener_owned(leader,server_port);
        if(listener<0) return -1;
        if(listener!=1) return 0;
        identity=malbit_owned_ollama_process_identity(leader,expected_executable,after,4);
        if(identity!=1) return identity;
        if(memcmp(before,after,sizeof(before))!=0) return 0;
        /* Re-read the caller after listener/identity observations as well. */
        got=proc_pidfdinfo(getpid(),client_fd,PROC_PIDFDSOCKETINFO,&client_after,sizeof(client_after));
        if(got!=(int)sizeof(client_after)) return -1;
        if(!exact_established(&client_after,local->sin_addr.s_addr,remote->sin_addr.s_addr,client_port,server_port)
           || !same_socket_cookie(&client_before,&client_after)) return 0;
        return 2;
    }
    got=proc_pidfdinfo(leader,accepted_fd,PROC_PIDFDSOCKETINFO,&server_after,sizeof(server_after));
    if(got!=(int)sizeof(server_after)) return -1;
    if(!exact_established(&client_after,local->sin_addr.s_addr,remote->sin_addr.s_addr,client_port,server_port)
       || !exact_established(&server_after,remote->sin_addr.s_addr,local->sin_addr.s_addr,server_port,client_port)
       || !same_socket_cookie(&client_before,&client_after)
       || !same_socket_cookie(&server_before,&server_after)) return 0;
    identity=malbit_owned_ollama_process_identity(leader,expected_executable,after,4);
    if(identity!=1) return identity;
    if(memcmp(before,after,sizeof(before))!=0) return 0;
    out[0]=before[0];out[1]=before[1];out[2]=birth_sec;out[3]=birth_usec;
    out[4]=(uint64_t)getpid();out[5]=(uint64_t)client_fd;
    out[6]=client_port;out[7]=server_port;
    out[8]=ntohl(local->sin_addr.s_addr);out[9]=ntohl(remote->sin_addr.s_addr);
    out[10]=(uint64_t)accepted_fd;out[11]=(uint64_t)matches;
    return 1;
}

/* Closed startup observation purpose. These limits are admission ceilings, not a
 * claim about the vendor's maximum process or descriptor requirements. */
#define OWNED_MEMBERS 16
#define OWNED_SOCKETS 64
#define OWNED_ROW 7

/* Addresses use network-order bytes; IPv4 occupies the first four bytes and
 * requires the remaining twelve bytes to be zero. Reserved/unknown TCP states
 * are errors. A wholly unbound CLOSED socket is neutral; every material tuple
 * must be canonical loopback. This checks observations, not kernel isolation
 * from other loopback services. */
int malbit_owned_ollama_tcp_endpoint_allowed(int family,int state,const uint8_t *local,
    const uint8_t *remote,uint16_t local_port,uint16_t remote_port) {
    if(!local || !remote || (family!=AF_INET && family!=AF_INET6)
       || state<TSI_S_CLOSED || state>TSI_S_TIME_WAIT) return -1;
    static const uint8_t zero[16]={0};
    static const uint8_t ipv4[16]={127,0,0,1};
    static const uint8_t ipv6[16]={0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1};
    const uint8_t *expected=family==AF_INET?ipv4:ipv6;
    if(state==TSI_S_CLOSED && local_port==0 && remote_port==0
       && memcmp(local,zero,16)==0 && memcmp(remote,zero,16)==0) return 1;
    if(local_port<=1024 || local_port==11434 || memcmp(local,expected,16)!=0) return 0;
    if(state==TSI_S_LISTEN)
        return remote_port==0 && memcmp(remote,zero,16)==0;
    return remote_port>1024 && remote_port!=11434 && memcmp(remote,expected,16)==0;
}

/* Pure roster validation is also used after each actual kernel sweep.
 * row=[pid,ppid,pgid,birthSec,birthUsec,role(0daemon/1runner),tcpCount]. */
int malbit_owned_ollama_group_roster_valid(int leader,uint64_t birth_sec,uint64_t birth_usec,
    const uint64_t *rows,int count,int member_cap) {
    if(leader<=0 || birth_sec==0 || birth_usec>=1000000 || !rows
       || member_cap<1 || member_cap>OWNED_MEMBERS || count<1 || count>member_cap) return -1;
    int original=-1;
    for(int i=0;i<count;++i) {
        const uint64_t *r=rows+i*OWNED_ROW;
        if(r[0]==0 || r[0]>INT32_MAX || r[1]>INT32_MAX || r[2]!=(uint64_t)leader
           || r[3]==0 || r[4]>=1000000 || r[6]>OWNED_SOCKETS
           || (i && rows[(i-1)*OWNED_ROW]>=r[0])) return 0;
        if(r[0]==(uint64_t)leader) {
            if(original>=0 || r[5]!=0 || r[3]!=birth_sec || r[4]!=birth_usec) return 0;
            original=i;
        } else if(r[5]!=1) return 0;
    }
    if(original<0) return 0;
    for(int i=0;i<count;++i) {
        int current=i;
        for(int depth=0;current!=original;++depth) {
            if(depth>=count) return 0;
            uint64_t parent=rows[current*OWNED_ROW+1];
            int found=-1;
            for(int j=0;j<count;++j) if(rows[j*OWNED_ROW]==parent) found=j;
            if(found<0) return 0;
            const uint64_t *child=rows+current*OWNED_ROW,*ancestor=rows+found*OWNED_ROW;
            if(ancestor[3]>child[3] || (ancestor[3]==child[3] && ancestor[4]>child[4])) return 0;
            current=found;
        }
    }
    return 1;
}

struct owned_socket {
    uint64_t object,pcb,generation;
    int fd,family,state;
    uint16_t local_port,remote_port;
    uint8_t local[16],remote[16];
};
struct owned_member {
    uint64_t row[OWNED_ROW];
    struct owned_socket sockets[OWNED_SOCKETS];
};

/* Equality of an already validated observed process generation. TCP count and
 * socket state are incidental; both callers still require complete endpoint
 * sweeps plus the separate exact connected-socket proof before bytes. */
int malbit_owned_ollama_member_identity_equal(const uint64_t *a,const uint64_t *b,int capacity) {
    if(!a || !b || capacity!=OWNED_ROW) return -1;
    return memcmp(a,b,6*sizeof(uint64_t))==0;
}

static int owned_same_member(const struct owned_member *a,const struct owned_member *b) {
    return malbit_owned_ollama_member_identity_equal(a->row,b->row,OWNED_ROW)==1;
}

static int owned_same_process(const struct proc_bsdinfo *a,const struct proc_bsdinfo *b) {
    return a->pbi_pid==b->pbi_pid && a->pbi_ppid==b->pbi_ppid && a->pbi_pgid==b->pbi_pgid
        && a->pbi_uid==b->pbi_uid && a->pbi_start_tvsec==b->pbi_start_tvsec
        && a->pbi_start_tvusec==b->pbi_start_tvusec && b->pbi_status!=5
        && !(b->pbi_flags&PROC_FLAG_INEXIT);
}

static int owned_member_sweep(int pid,int leader,const char *expected,struct owned_member *out) {
    struct proc_bsdinfo before,after;
    if(proc_pidinfo(pid,PROC_PIDTBSDINFO,0,&before,sizeof(before))!=(int)sizeof(before)) return -1;
    if(before.pbi_pid!=(uint32_t)pid || before.pbi_pgid!=(uint32_t)leader
       || before.pbi_uid!=getuid() || before.pbi_start_tvsec==0
       || before.pbi_start_tvusec>=1000000 || before.pbi_status==5
       || (before.pbi_flags&PROC_FLAG_INEXIT)) return 0;
    int path=malbit_owned_ollama_pid_path(pid,expected);
    if(path!=1) return path;
    struct proc_fdinfo fds[4096];
    int n=proc_pidinfo(pid,PROC_PIDLISTFDS,0,fds,sizeof(fds));
    if(n<=0 || n%(int)sizeof(fds[0]) || n>=(int)sizeof(fds)) return -1;
    int count=0;
    for(int i=0;i<n/(int)sizeof(fds[0]);++i) {
        if(fds[i].proc_fdtype!=PROX_FDTYPE_SOCKET) continue;
        struct socket_fdinfo socket;
        if(proc_pidfdinfo(pid,fds[i].proc_fd,PROC_PIDFDSOCKETINFO,&socket,sizeof(socket))!=(int)sizeof(socket)) return -1;
        if(socket.psi.soi_family==AF_UNIX) continue;
        if(socket.psi.soi_family!=AF_INET && socket.psi.soi_family!=AF_INET6) return -1;
        if(socket.psi.soi_kind!=SOCKINFO_TCP || socket.psi.soi_type!=SOCK_STREAM) return 0;
        if(count==OWNED_SOCKETS || socket.psi.soi_so==0 || socket.psi.soi_pcb==0) return -1;
        struct owned_socket value={0};
        const struct tcp_sockinfo *tcp=&socket.psi.soi_proto.pri_tcp;
        value.fd=fds[i].proc_fd;value.family=socket.psi.soi_family;value.state=tcp->tcpsi_state;
        value.object=socket.psi.soi_so;value.pcb=socket.psi.soi_pcb;value.generation=tcp->tcpsi_ini.insi_gencnt;
        value.local_port=ntohs((uint16_t)tcp->tcpsi_ini.insi_lport);
        value.remote_port=ntohs((uint16_t)tcp->tcpsi_ini.insi_fport);
        if(value.family==AF_INET) {
            memcpy(value.local,&tcp->tcpsi_ini.insi_laddr.ina_46.i46a_addr4,4);
            memcpy(value.remote,&tcp->tcpsi_ini.insi_faddr.ina_46.i46a_addr4,4);
        } else {
            memcpy(value.local,&tcp->tcpsi_ini.insi_laddr.ina_6,16);
            memcpy(value.remote,&tcp->tcpsi_ini.insi_faddr.ina_6,16);
        }
        int allowed=malbit_owned_ollama_tcp_endpoint_allowed(value.family,value.state,value.local,value.remote,
            value.local_port,value.remote_port);
        if(allowed!=1) return allowed;
        int at=count;
        while(at>0 && out->sockets[at-1].fd>value.fd) {out->sockets[at]=out->sockets[at-1];--at;}
        if((at>0 && out->sockets[at-1].fd==value.fd) || (at<count && out->sockets[at].fd==value.fd)) return -1;
        out->sockets[at]=value;++count;
    }
    if(proc_pidinfo(pid,PROC_PIDTBSDINFO,0,&after,sizeof(after))!=(int)sizeof(after)) return -1;
    if(!owned_same_process(&before,&after)) return 0;
    path=malbit_owned_ollama_pid_path(pid,expected);
    if(path!=1) return path;
    out->row[0]=pid;out->row[1]=before.pbi_ppid;out->row[2]=leader;
    out->row[3]=before.pbi_start_tvsec;out->row[4]=before.pbi_start_tvusec;
    out->row[5]=pid==leader?0:1;out->row[6]=(uint64_t)count;
    return 1;
}

static int owned_group_sweep(int leader,const char *daemon,const char *runner,
    uint64_t birth_sec,uint64_t birth_usec,int member_cap,struct owned_member *out,int *count_out) {
    int pids[4096];
    int count=malbit_owned_ollama_group_members(leader,pids,4096);
    if(count<=0) return -1;
    if(count>member_cap) return 0;
    for(int i=0;i<count;++i) {
        if(pids[i]<=0) return -1;
        for(int j=i;j>0 && pids[j]<pids[j-1];--j) {int p=pids[j];pids[j]=pids[j-1];pids[j-1]=p;}
    }
    uint64_t rows[OWNED_MEMBERS*OWNED_ROW]={0};
    for(int i=0;i<count;++i) {
        if(i && pids[i]==pids[i-1]) return -1;
        int status=owned_member_sweep(pids[i],leader,pids[i]==leader?daemon:runner,&out[i]);
        if(status!=1) return status;
        memcpy(rows+i*OWNED_ROW,out[i].row,sizeof(out[i].row));
    }
    int valid=malbit_owned_ollama_group_roster_valid(leader,birth_sec,birth_usec,rows,count,member_cap);
    if(valid!=1) return valid;
    *count_out=count;return 1;
}

/* No socket/process mutation or ownership adoption. Success is one stable
 * bounded observation; callers must compose retained-socket proof immediately
 * before sending. It cannot supply original consuming waits for grandchildren.
 * out=[count,row7...,zeroTail], capacity=1+7*member_cap. */
int malbit_owned_ollama_group_owned(int leader,const char *daemon,const char *runner,
    uint64_t birth_sec,uint64_t birth_usec,int member_cap,uint64_t *out,int capacity) {
    if(leader<=0 || !daemon || !runner || daemon[0]!='/' || runner[0]!='/'
       || strcmp(daemon,runner)==0 || birth_sec==0 || birth_usec>=1000000
       || member_cap<1 || member_cap>OWNED_MEMBERS || !out || capacity!=1+OWNED_ROW*member_cap) return -1;
    struct owned_member before[OWNED_MEMBERS]={0},after[OWNED_MEMBERS]={0};
    int before_count=0,after_count=0;
    int status=owned_group_sweep(leader,daemon,runner,birth_sec,birth_usec,member_cap,before,&before_count);
    if(status!=1) return status;
    status=owned_group_sweep(leader,daemon,runner,birth_sec,birth_usec,member_cap,after,&after_count);
    if(status!=1) return status;
    if(before_count!=after_count) return 0;
    for(int i=0;i<before_count;++i) if(!owned_same_member(&before[i],&after[i])) return 0;
    uint64_t witness[1+OWNED_MEMBERS*OWNED_ROW]={0};witness[0]=(uint64_t)before_count;
    for(int i=0;i<before_count;++i) memcpy(witness+1+i*OWNED_ROW,before[i].row,sizeof(before[i].row));
    memcpy(out,witness,(size_t)capacity*sizeof(uint64_t));return 1;
}
