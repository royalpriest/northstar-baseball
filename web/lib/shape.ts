import { isMissing } from "@/lib/format";
import type { PlayerSummary } from "@/lib/types";

export type HitterType = "complete" | "slugger" | "contact" | "eye" | "mixed";

export const HITTER_TYPES: Record<HitterType, { label: string; color: string; description: string }> = {
  complete: { label: "Complete hitter", color: "#6f88ff", description: "Strong on all three lenses. The rarest shape." },
  slugger: { label: "Slugger", color: "#ff9f45", description: "Misses often, punishes what he hits." },
  contact: { label: "Bat-to-ball", color: "#2cd3bc", description: "Puts the ball in play, light on damage." },
  eye: { label: "Patient eye", color: "#c084fc", description: "Strike-zone judgement leads the profile." },
  mixed: { label: "Mixed profile", color: "#7c8494", description: "No single standout lens." },
};

export const LENS_COLORS = { selection: "#6f88ff", contact: "#2cd3bc", damage: "#ff9f45" } as const;

export type Lenses = { selection: number | null; contact: number | null; damage: number | null };

export function lensesOf(player: PlayerSummary): Lenses {
  const read = (value?: number | null) => (isMissing(value) ? null : Math.max(0, Math.min(100, value)));
  return {
    selection: read(player.selection_context_percentile),
    contact: read(player.contact_context_percentile),
    damage: read(player.damage_context_percentile),
  };
}

export function hasFullShape(lenses: Lenses): lenses is { selection: number; contact: number; damage: number } {
  return lenses.selection !== null && lenses.contact !== null && lenses.damage !== null;
}

/** Descriptive grouping of the three lenses. Not a rating: it only names the shape. */
export function hitterType(lenses: Lenses): HitterType | null {
  if (!hasFullShape(lenses)) return null;
  const { selection: s, contact: c, damage: d } = lenses;
  if (s >= 55 && c >= 55 && d >= 55) return "complete";
  if (d >= 65 && c < 50) return "slugger";
  if (c >= 65 && d < 50) return "contact";
  if (s >= 70) return "eye";
  return "mixed";
}

/** One plain-English sentence per lens, joined. Missing lenses are skipped, never guessed. */
export function shapeSentence(lenses: Lenses): string {
  const parts: string[] = [];
  const { selection: s, contact: c, damage: d } = lenses;
  if (c !== null)
    parts.push(c >= 90 ? "Almost never misses" : c >= 70 ? "Makes plenty of contact" : c >= 40 ? "Makes about average contact" : c >= 15 ? "Swings and misses often" : "Misses more than almost anyone");
  if (s !== null)
    parts.push(s >= 90 ? "Picks his pitches like almost no one" : s >= 70 ? "Swings at good pitches" : s >= 40 ? "Makes average swing decisions" : s >= 15 ? "Chases more than most" : "Chases a lot");
  if (d !== null)
    parts.push(d >= 97 ? "And when he connects, nobody does more damage" : d >= 80 ? "And when he connects, he punishes the ball" : d >= 40 ? "And the damage on contact is about average" : d >= 15 ? "But the contact rarely does real damage" : "But the contact is mostly soft");
  return parts.length ? `${parts.join(". ")}.` : "Not enough data for a full read.";
}

export function shapeDistance(a: Lenses, b: Lenses): number {
  if (!hasFullShape(a) || !hasFullShape(b)) return Number.POSITIVE_INFINITY;
  return Math.hypot(a.selection - b.selection, a.contact - b.contact, a.damage - b.damage);
}

export function playerTeam(player: PlayerSummary): string {
  return player.primary_team_2025 ?? "MLB";
}

export function playerPa(player: PlayerSummary): number | null {
  const value = player.season_plate_appearances ?? player.plate_appearances;
  return isMissing(value) ? null : value;
}
