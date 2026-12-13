"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { HitterShape } from "@/components/broadcast/hitter-shape";
import { decimal, integer, percentileValue, signed } from "@/lib/format";
import { HITTER_TYPES, LENS_COLORS, hitterType, lensesOf, playerPa, playerTeam, shapeSentence } from "@/lib/shape";
import type { PlayerSummary } from "@/lib/types";

const ROTATE_MS = 7000;

function Gauge({ value, color, label }: { value: number | null; color: string; label: string }) {
  const radius = 22;
  const circumference = 2 * Math.PI * radius;
  const offset = value === null ? circumference : circumference * (1 - value / 100);
  return (
    <div className="gauge">
      <svg width="54" height="54" viewBox="0 0 54 54" aria-hidden="true">
        <circle cx="27" cy="27" r={radius} fill="none" stroke="rgba(255,255,255,.08)" strokeWidth="6" />
        <circle
          className="gauge__arc"
          cx="27"
          cy="27"
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          transform="rotate(-90 27 27)"
        />
      </svg>
      <div>
        <b>{percentileValue(value)}</b>
        <span>{label}</span>
      </div>
    </div>
  );
}

export function OnDeck({ players }: { players: PlayerSummary[] }) {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  const [cycle, setCycle] = useState(0);
  const timer = useRef<number | undefined>(undefined);

  const go = useCallback(
    (step: number) => {
      setIndex((current) => (current + step + players.length) % players.length);
      setCycle((current) => current + 1);
    },
    [players.length],
  );

  useEffect(() => {
    window.clearTimeout(timer.current);
    if (paused || players.length < 2) return;
    timer.current = window.setTimeout(() => go(1), ROTATE_MS);
    return () => window.clearTimeout(timer.current);
  }, [go, paused, players.length, cycle]);

  const player = players[index];
  if (!player) return null;

  const lenses = lensesOf(player);
  const type = hitterType(lenses);
  const meta = type ? HITTER_TYPES[type] : null;
  const color = meta?.color ?? "#6f88ff";
  const [first, ...rest] = player.player_name.split(" ");
  const last = rest.join(" ") || first;
  const nameSize = last.length <= 7 ? 104 : Math.max(56, Math.round((104 * 7.4) / last.length));
  const next = players[(index + 1) % players.length];

  return (
    <section
      className="on-deck"
      style={{ "--glow": `${color}44` } as React.CSSProperties}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
      aria-roledescription="carousel"
      aria-label="Featured hitters"
    >
      <div className="on-deck__inner" key={player.batter} aria-live="polite">
        <div className="on-deck__copy">
          <span className="kick">
            <span className="kick__bar" />
            On deck · {index + 1} of {players.length}
          </span>
          <h1 className="on-deck__name">
            <span className="on-deck__first">{first}</span>
            <span className="on-deck__last" style={{ ["--name-size" as string]: `${nameSize}px` }}>
              {last}
            </span>
          </h1>
          <div className="tag-row">
            {meta ? (
              <span className="tag" style={{ color, borderColor: `${color}55`, background: `${color}22` }}>
                <i style={{ background: color }} />
                {meta.label}
              </span>
            ) : null}
            <span className="tag">{playerTeam(player)}</span>
          </div>
          <p className="on-deck__blurb">{shapeSentence(lenses)}</p>
          <div className="gauges">
            <Gauge value={lenses.selection} color={LENS_COLORS.selection} label="Selection" />
            <Gauge value={lenses.contact} color={LENS_COLORS.contact} label="Contact" />
            <Gauge value={lenses.damage} color={LENS_COLORS.damage} label="Damage" />
          </div>
          <div className="cta-row">
            <Link className="bc-button bc-button--primary" href={`/players/${player.batter}`}>
              Open full profile →
            </Link>
            <Link className="bc-button" href={`/compare?player=${player.batter}`}>
              Compare him
            </Link>
          </div>
        </div>
        <div className="on-deck__stage">
          <HitterShape layers={[{ lenses, color }]} size={430} pad={34} glow label={`${player.player_name} hitter shape`} />
          <div className="on-deck__axis on-deck__axis--top">SELECTION<b>{percentileValue(lenses.selection)}</b></div>
          <div className="on-deck__axis on-deck__axis--left">CONTACT<b>{percentileValue(lenses.contact)}</b></div>
          <div className="on-deck__axis on-deck__axis--right">DAMAGE<b>{percentileValue(lenses.damage)}</b></div>
        </div>
      </div>
      <div className="on-deck__rail">
        <div className="stat-rail">
          <div><b>{decimal(player.woba)}</b><span>wOBA</span></div>
          <div><b>{signed(player.re24_per_100_pa, 2)}</b><span>RE24 / 100 PA</span></div>
          <div><b>{integer(playerPa(player))}</b><span>Plate appearances</span></div>
        </div>
        <div className="pager">
          {next ? <span className="pager__next">Up next · <b>{next.player_name.split(" ").slice(-1)[0].toUpperCase()}</b></span> : null}
          <button type="button" onClick={() => go(-1)} aria-label="Previous hitter">‹</button>
          <div className="pager__progress"><i key={`${player.batter}-${cycle}`} className={paused ? "is-paused" : ""} /></div>
          <button type="button" onClick={() => go(1)} aria-label="Next hitter">›</button>
        </div>
      </div>
    </section>
  );
}
