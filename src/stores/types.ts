import type { SettingsSlice } from "./slices/settingsSlice";
import type { UiSlice } from "./slices/uiSlice";
import type { CaptureSlice } from "./slices/captureSlice";
import type { SessionSlice } from "./slices/sessionSlice";
import type { TranscriptSlice } from "./slices/transcriptSlice";
import type { NotesSlice } from "./slices/notesSlice";
import type { ClaimsSlice } from "./slices/claimsSlice";
import type { LedgerSlice } from "./slices/ledgerSlice";
import type { SearchSlice } from "./slices/searchSlice";
import type { ChatSlice } from "./slices/chatSlice";
import type { ChangeReviewSlice } from "./slices/changeReviewSlice";
import type { EomSlice } from "./slices/eomSlice";
import type { PurgeSlice } from "./slices/purgeSlice";
import type { PreferencesSlice } from "./slices/preferencesSlice";
import type { KnowledgeSlice } from "./slices/knowledgeSlice";
import type { TermLearningSlice } from "./slices/termLearningSlice";

// The combined shape of useAppStore. Split across slice files under
// ./slices/ (zustand "slices pattern"); this is the single place that
// stitches them back into one type so each slice's StateCreator can be
// typed against the full store.
export type AppState = SettingsSlice
  & UiSlice
  & CaptureSlice
  & SessionSlice
  & TranscriptSlice
  & NotesSlice
  & ClaimsSlice
  & LedgerSlice
  & SearchSlice
  & ChatSlice
  & ChangeReviewSlice
  & EomSlice
  & PurgeSlice
  & PreferencesSlice
  & KnowledgeSlice
  & TermLearningSlice;
