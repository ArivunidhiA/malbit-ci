let epoch = 0;

export const storageEpoch = (): number => epoch;
export const advanceStorageEpoch = (): number => ++epoch;
