import Foundation
import CoreAudio

// CoreAudio documents CFNumber(1) as process-private/nonpersistent, and a
// nonzero tapautostart as a potentially blocking wait for another audio source.
enum ProcessTapOwnership {
    static func specification(uid: String, tapUID: String) -> [String: Any] {
        [kAudioAggregateDeviceNameKey: "Malbit private capture",
         kAudioAggregateDeviceUIDKey: uid,
         kAudioAggregateDeviceIsPrivateKey: NSNumber(value: 1),
         kAudioAggregateDeviceTapAutoStartKey: NSNumber(value: 0),
         kAudioAggregateDeviceTapListKey: [[kAudioSubTapUIDKey: tapUID,
                                          kAudioSubTapDriftCompensationKey: NSNumber(value: 1)]]]
    }
    static func verifies(_ composition: [String: Any], uid: String, tapUID: String) -> Bool {
        guard let ownership = composition[kAudioAggregateDeviceIsPrivateKey] as? NSNumber,
              CFGetTypeID(ownership) == CFNumberGetTypeID(), ownership.intValue == 1,
              let automatic = composition[kAudioAggregateDeviceTapAutoStartKey] as? NSNumber,
              CFGetTypeID(automatic) == CFNumberGetTypeID(), automatic.intValue == 0,
              composition[kAudioAggregateDeviceUIDKey] as? String == uid,
              let taps = composition[kAudioAggregateDeviceTapListKey] as? [[String: Any]],
              taps.count == 1, taps[0][kAudioSubTapUIDKey] as? String == tapUID else { return false }
        return true
    }
}
