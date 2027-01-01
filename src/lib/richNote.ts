import type { JSONContent } from "@tiptap/core";

export interface RichNote { version: 1; doc: JSONContent }

/** The wire grammar is deliberately smaller than HTML or the Tiptap defaults. */
export function richNoteText(value: unknown): string {
  const object = (value: unknown): Record<string, unknown> => {
    if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid rich note");
    return value as Record<string, unknown>;
  };
  const keys = (node: Record<string, unknown>, allowed: string[]) => {
    if (Object.keys(node).some((key) => !allowed.includes(key))) throw new Error("Unsupported rich note field");
  };
  const envelope = object(value);
  keys(envelope, ["version", "doc"]);
  if (envelope.version !== 1 || !("doc" in envelope)) throw new Error("Unsupported rich note version");
  let count = 0;
  const project = (value: unknown, expected: string[]): string => {
    const node = object(value);
    if (++count > 10_000 || !expected.includes(node.type as string)) throw new Error("Unsupported rich note node");
    if (node.type === "text") {
      keys(node, ["type", "text", "marks"]);
      if (typeof node.text !== "string" || !node.text || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u.test(node.text)) throw new Error("Invalid rich note text");
      const marks = "marks" in node ? node.marks : [];
      if (!Array.isArray(marks) || marks.length > 4) throw new Error("Invalid rich note marks");
      const seen = new Set();
      for (const value of marks) {
        const mark = object(value);
        keys(mark, ["type"]);
        if (!["bold", "italic", "strike", "code"].includes(mark.type as string) || seen.has(mark.type)) throw new Error("Unsupported rich note mark");
        seen.add(mark.type);
      }
      return node.text;
    }
    if (node.type === "hardBreak") { keys(node, ["type"]); return "\n"; }
    keys(node, ["type", "content"]);
    const content = "content" in node ? node.content : [];
    if (!Array.isArray(content) || content.length > 10_000 || (node.type === "doc" && !content.length)) throw new Error("Invalid rich note content");
    return content.map((child) => project(child, node.type === "doc" ? ["paragraph"] : ["text", "hardBreak"]))
      .join(node.type === "doc" ? "\n" : "");
  };
  const text = project(envelope.doc, ["doc"]);
  // Python's persisted JSON uses spaces after delimiters; measure that same
  // conservative representation rather than the smaller JS serialization.
  const serialize = (value: unknown): string => {
    if (Array.isArray(value)) return `[${value.map(serialize).join(", ")}]`;
    if (value && typeof value === "object") return `{${Object.entries(value).map(([key, child]) => `${JSON.stringify(key)}: ${serialize(child)}`).join(", ")}}`;
    return JSON.stringify(value);
  };
  const serialized = serialize(value);
  if (new TextEncoder().encode(serialized).length > 262_144) throw new Error("Rich note is too large");
  return text;
}

export function literalNote(body: string): RichNote {
  return { version: 1, doc: { type: "doc", content: body.split("\n").map((text) => ({
    type: "paragraph", ...(text ? { content: [{ type: "text", text }] } : {}),
  })) } };
}

export const sameRichNote = (a: RichNote | undefined, b: RichNote | undefined) =>
  JSON.stringify(a) === JSON.stringify(b);
