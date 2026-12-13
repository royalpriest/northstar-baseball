"use client";

import Link from "next/link";
import { useState } from "react";
import { HitterShape } from "@/components/broadcast/hitter-shape";
import { decimal, integer, percentileValue, signed } from "@/lib/format";
import { HITTER_TYPES, hitterType, lensesOf, playerPa } from "@/lib/shape";
import type { PlayerSummary } from "@/lib/types";

export function DugoutCard({ player, order }: { player: PlayerSummary; order: number }) {
  const [flipped, setFlipped] = useState(false);
  const lenses = lensesOf(player);
  const type = hitterType(lenses);
  const meta = type ? HITTER_TYPES[type] : null;
  const color = meta?.color ?? "#7c8494";

  return (
    <div className={`dugout-card ${flipped ? "dugout-card--flipped" : ""}`}>
      <button
        type="button"
        className="dugout-card__face dugout-card__front"
        onClick={() => setFlipped(true)}
        aria-label={`Show ${player.player_name}'s numbers`}
        tabIndex={flipped ? -1 : 0}
      >
        <span className="dugout-card__no" aria-hidden="true">{String(order).padStart(2, "0")}</span>
        <span className="dugout-card__type" style={{ color }}>{meta?.label ?? "Partial profile"}</span>
        <span className="dugout-card__shape">
          <HitterShape layers={[{ lenses, color }]} size={130} pad={8} />
        </span>
        <b>{player.player_name}</b>
        <span className="mono">TOR · {integer(playerPa(player))} PA</span>
      </button>
      <div className="dugout-card__face dugout-card__back" aria-hidden={!flipped}>
        <button type="button" className="dugout-card__close" onClick={() => setFlipped(false)} tabIndex={flipped ? 0 : -1} aria-label="Flip back">
          ↺
        </button>
        <b>{player.player_name}</b>
        {[
          ["Selection", percentileValue(lenses.selection)],
          ["Contact", percentileValue(lenses.contact)],
          ["Damage", percentileValue(lenses.damage)],
          ["wOBA", decimal(player.woba)],
          ["RE24 / 100", signed(player.re24_per_100_pa, 2)],
        ].map(([label, value]) => (
          <div className="dugout-card__row" key={label}>
            {label}
            <b>{value}</b>
          </div>
        ))}
        <Link href={`/players/${player.batter}`} className="bc-button bc-button--primary bc-button--small" tabIndex={flipped ? 0 : -1}>
          Open profile
        </Link>
      </div>
    </div>
  );
}
