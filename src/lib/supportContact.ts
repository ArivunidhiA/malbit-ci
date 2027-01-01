import type { UiLanguage } from "../types";
import { uiText } from "./uiLanguage";

/**
 * M-70 — Malbit's single support destination.
 *
 * Malbit is an internal, single-owner product: there is no helpdesk, no queue,
 * and no ticketing system. The honest support story is therefore self-service
 * diagnostics (the error-code table in `USER_GUIDE.md` §6 and the registry in
 * `docs/CAPTURE_INCIDENTS_AND_SUPPORT.md`) plus ONE owner contact — and until
 * the owner names that contact, the UI says so instead of inventing a channel.
 *
 * ┌─ OWNER DECISION — this constant is the only place it is recorded ────────┐
 * │ Leave it `null` (shipped default) and Malbit tells the user to keep the  │
 * │ diagnostics with the affected meeting; no address is implied.            │
 * │                                                                          │
 * │ To turn support on, replace `null` with the real destination string —    │
 * │ an email address, an internal chat handle, or an issue-tracker URL. No   │
 * │ example is written here on purpose: an example address in the shipped    │
 * │ tree is exactly the thing that gets mistaken for a working channel.      │
 * │                                                                          │
 * │ Two places outside this module quote the same fact and must be updated   │
 * │ in the same change (they are not importable from here):                  │
 * │   • `content_free_support_summary` in `src-tauri/src/commands.rs`        │
 * │     — the "Support destination: not configured" line of the copied text  │
 * │     and the `support.contact_configured` field of `diagnostics.json`.    │
 * │   • `USER_GUIDE.md` §6, last paragraph.                                  │
 * └──────────────────────────────────────────────────────────────────────────┘
 */
export const SUPPORT_CONTACT: string | null = null;

/** True once the owner has recorded a real destination above. */
export function supportContactConfigured(): boolean {
  return Boolean(SUPPORT_CONTACT && SUPPORT_CONTACT.trim());
}

/**
 * The one honest sentence the UI shows about where a report goes. Never
 * invents a channel: with no configured contact it tells the user what to do
 * with the diagnostics they just produced.
 */
export function supportDestinationLine(language: UiLanguage): string {
  const contact = SUPPORT_CONTACT?.trim();
  if (contact) {
    return uiText(
      language,
      `Send the summary — and the export if you made one — to ${contact}. Nothing is sent for you.`,
      `요약을(내보낸 파일이 있다면 함께) ${contact}(으)로 보내세요. Malbit이 대신 보내지 않습니다.`,
    );
  }
  return uiText(
    language,
    "No support address is configured in this build, so Malbit will not send this anywhere. Keep the summary with the affected meeting and pass it to the person who maintains Malbit.",
    "이 버전에는 지원 연락처가 설정되어 있지 않아 Malbit이 어디로도 전송하지 않습니다. 요약을 해당 회의와 함께 보관했다가 Malbit 관리자에게 전달하세요.",
  );
}
