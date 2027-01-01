// One source for caption text sizes in every view (Notch, Window, Full screen).
// "primary"/"secondary" are the larger/smaller line of a caption pair. The
// "small" step is the base; "large" and "room" scale it (same ratios as before).
export const CAPTION_PRIMARY = "text-[0.8125rem]";
export const CAPTION_SECONDARY = "text-[0.6875rem]";

export const CAPTION_SIZES = {
  small: { primary: CAPTION_PRIMARY, secondary: CAPTION_SECONDARY },
  medium: { primary: CAPTION_PRIMARY, secondary: CAPTION_SECONDARY },
  large: { primary: "text-[1.03rem]", secondary: "text-[0.79rem]" },
  room: { primary: "text-[1.73rem]", secondary: "text-[1.08rem]" },
} as const;
