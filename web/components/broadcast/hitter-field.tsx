"use client";

import { useRouter } from "next/navigation";
import { useMemo, useRef, useState } from "react";
import { HITTER_TYPES, type HitterType, hitterType, lensesOf, playerPa, playerTeam } from "@/lib/shape";
import { percentileValue } from "@/lib/format";
import type { PlayerSummary } from "@/lib/types";

const W = 960;
const H = 540;
const P = { l: 46, r: 18, t: 20, b: 40 };
const X = (v: number) => P.l + (v / 100) * (W - P.l - P.r);
const Y = (v: number) => H - P.b - (v / 100) * (H - P.t - P.b);

type Point = { player: PlayerSummary; type: HitterType; contact: number; damage: number; selection: number };

export function HitterField({ players }: { players: PlayerSummary[] }) {
  const router = useRouter();
  const [filter, setFilter] = useState<HitterType | null>(null);
  const [hover, setHover] = useState<{ point: Point; x: number; y: number } | null>(null);
  const [armed, setArmed] = useState<number | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const pointerType = useRef("mouse");

  const points = useMemo(() => {
    const list: Point[] = [];
    for (const player of players) {
      const lenses = lensesOf(player);
      const type = hitterType(lenses);
      if (!type || lenses.contact === null || lenses.damage === null || lenses.selection === null) continue;
      list.push({ player, type, contact: lenses.contact, damage: lenses.damage, selection: lenses.selection });
    }
    return list;
  }, [players]);

  const counts = useMemo(() => {
    const result: Partial<Record<HitterType, number>> = {};
    for (const point of points) result[point.type] = (result[point.type] ?? 0) + 1;
    return result;
  }, [points]);

  function show(point: Point, clientX: number, clientY: number) {
    const box = wrap.current?.getBoundingClientRect();
    if (!box) return;
    setHover({ point, x: Math.min(clientX - box.left + 14, box.width - 200), y: clientY - box.top - 12 });
  }

  function activate(point: Point, clientX: number, clientY: number) {
    // On touch, the first tap identifies the hitter and the second opens him.
    if (pointerType.current === "touch" && armed !== point.player.batter) {
      setArmed(point.player.batter);
      show(point, clientX, clientY);
      return;
    }
    router.push(`/players/${point.player.batter}`);
  }

  return (
    <div className="field" ref={wrap}>
      <div className="chip-row" role="group" aria-label="Filter by hitter type">
        <button type="button" className={`chip ${filter ? "" : "chip--on"}`} onClick={() => setFilter(null)}>
          All <small>{points.length}</small>
        </button>
        {(Object.keys(HITTER_TYPES) as HitterType[])
          .filter((key) => counts[key])
          .map((key) => (
            <button
              type="button"
              key={key}
              className={`chip ${filter === key ? "chip--on" : ""}`}
              onClick={() => setFilter(filter === key ? null : key)}
              aria-pressed={filter === key}
            >
              <i style={{ background: HITTER_TYPES[key].color }} />
              {HITTER_TYPES[key].label} <small>{counts[key]}</small>
            </button>
          ))}
      </div>
      <svg
        className="field__plot"
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label="Every hitter plotted by contact percentile across and damage percentile up"
        onPointerDown={(event) => (pointerType.current = event.pointerType)}
        onMouseLeave={() => setHover(null)}
      >
        <rect x={X(50)} y={Y(100)} width={X(100) - X(50)} height={Y(50) - Y(100)} fill="rgba(111,136,255,.06)" rx="8" />
        {[0, 25, 50, 75, 100].map((v) => {
          const stroke = v === 50 ? "rgba(255,255,255,.22)" : "rgba(255,255,255,.06)";
          const dash = v === 50 ? "4 6" : undefined;
          return (
            <g key={v}>
              <line x1={X(v)} x2={X(v)} y1={Y(0)} y2={Y(100)} stroke={stroke} strokeDasharray={dash} />
              <line y1={Y(v)} y2={Y(v)} x1={X(0)} x2={X(100)} stroke={stroke} strokeDasharray={dash} />
              <text x={X(v)} y={H - 18} className="field__tick" textAnchor="middle">{v}</text>
              <text x={P.l - 12} y={Y(v) + 4} className="field__tick" textAnchor="end">{v}</text>
            </g>
          );
        })}
        <text x={X(100)} y={H - 2} className="field__axis" textAnchor="end">CONTACT →</text>
        <text x={P.l - 40} y={12} className="field__axis">↑ DAMAGE</text>
        {points.map((point) => (
          <circle
            key={point.player.batter}
            className="field__dot"
            cx={X(point.contact)}
            cy={Y(point.damage)}
            r={3 + (playerPa(point.player) ?? 300) / 200}
            fill={HITTER_TYPES[point.type].color}
            fillOpacity={0.75}
            opacity={!filter || filter === point.type ? 1 : 0.07}
            tabIndex={!filter || filter === point.type ? 0 : -1}
            role="link"
            aria-label={`${point.player.player_name}, ${HITTER_TYPES[point.type].label}`}
            onMouseMove={(event) => show(point, event.clientX, event.clientY)}
            onClick={(event) => activate(point, event.clientX, event.clientY)}
            onKeyDown={(event) => {
              if (event.key === "Enter") router.push(`/players/${point.player.batter}`);
            }}
          />
        ))}
        {[
          ["COMPLETE HITTERS", 98, 97, "end"],
          ["SLUGGERS", 30, 97, "start"],
          ["BAT-TO-BALL", 98, 3, "end"],
          ["LOW ON BOTH", 2, 3, "start"],
        ].map(([label, x, y, anchor]) => (
          <text
            key={label as string}
            x={X(x as number)}
            y={Y(y as number) + ((y as number) > 50 ? 12 : 0)}
            className="field__zone"
            textAnchor={anchor as "start" | "end"}
          >
            {label}
          </text>
        ))}
      </svg>
      {hover ? (
        <div className="field__tip" style={{ left: hover.x, top: hover.y }}>
          <b>{hover.point.player.player_name}</b>
          {playerTeam(hover.point.player)} · {HITTER_TYPES[hover.point.type].label}
          <span>
            SEL {percentileValue(hover.point.selection)} · CON {percentileValue(hover.point.contact)} · DMG{" "}
            {percentileValue(hover.point.damage)}
          </span>
          {armed === hover.point.player.batter ? <em>Tap again to open</em> : null}
        </div>
      ) : null}
    </div>
  );
}
