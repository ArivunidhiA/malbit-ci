// Mutable id counter shared across slices (term prompts mint ids from it).
let idCounter = 0;

export function nextToastId(): number {
  return ++idCounter;
}
