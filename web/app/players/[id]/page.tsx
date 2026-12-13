import Link from "next/link";
import { notFound } from "next/navigation";
import { HitterShape } from "@/components/broadcast/hitter-shape";
import { PercentileBar } from "@/components/percentile-bar";
import { getLeaderboard, getPlayer, NorthStarApiError } from "@/lib/api";
import {
  decimal,
  integer,
  percentile,
  percentileValue,
  percentRate,
  signed,
} from "@/lib/format";
import {
  percentilePlainEnglish,
  playerInterpretation,
} from "@/lib/interpretation";
import {
  HITTER_TYPES,
  LENS_COLORS,
  hasFullShape,
  hitterType,
  lensesOf,
  playerTeam,
  shapeDistance,
  shapeSentence,
} from "@/lib/shape";
import type { PlayerSummary } from "@/lib/types";

const LENSES = [
  { key: "selection", label: "Selection" },
  { key: "contact", label: "Contact" },
  { key: "damage", label: "Damage" },
] as const;

// The league field gives the strips and similar shapes their context. If it
// cannot be loaded, the profile still renders without those two sections.
async function loadField(): Promise<PlayerSummary[]> {
  try {
    return (await getLeaderboard("all", "re24_per_100_pa", 500, 0)).items;
  } catch {
    return [];
  }
}

export const dynamic = "force-dynamic";

type Props = {
  params: Promise<{ id: string }>;
};

export default async function PlayerPage({ params }: Props) {
  const { id } = await params;

  let player;
  try {
    player = await getPlayer(id);
  } catch (error) {
    if (error instanceof NorthStarApiError && error.status === 404) {
      notFound();
    }
    throw error;
  }

  const field = await loadField();
  const place = [player.birth_city, player.birth_state_province, player.birth_country]
    .filter(Boolean)
    .join(", ");
  const interpretation = playerInterpretation(player);
  const lenses = lensesOf(player);
  const type = hitterType(lenses);
  const meta = type ? HITTER_TYPES[type] : null;
  const color = meta?.color ?? "#6f88ff";
  const similar = hasFullShape(lenses)
    ? field
        .filter((other) => other.batter !== player.batter)
        .map((other) => ({ other, distance: shapeDistance(lenses, lensesOf(other)) }))
        .filter(({ distance }) => Number.isFinite(distance))
        .sort((a, b) => a.distance - b.distance)
        .slice(0, 4)
    : [];

  return (
    <div className="page-shell page-shell--narrow editorial-profile">
      <section className="bc-profile-hero" style={{ "--glow": `${color}40` } as React.CSSProperties}>
        <div className="bc-profile-hero__copy">
          <span className="kick">
            <span className="kick__bar" />
            Hitter profile · 2025
          </span>
          <h1 className="on-deck__name">
            <span className="on-deck__first">{player.player_name.split(" ")[0]}</span>
            <span className="on-deck__last">{player.player_name.split(" ").slice(1).join(" ") || player.player_name}</span>
          </h1>
          <div className="tag-row">
            {meta ? (
              <span className="tag" style={{ color, borderColor: `${color}55`, background: `${color}22` }}>
                <i style={{ background: color }} />
                {meta.label}
              </span>
            ) : null}
            <span className="tag">{playerTeam(player)}</span>
            <span className="tag">{integer(player.season_plate_appearances)} PA</span>
            {player.canadian_born ? <span className="tag">Canadian-born</span> : null}
          </div>
          <p className="on-deck__blurb">{shapeSentence(lenses)}</p>
          {place ? <p className="editorial-profile__place">Born {place}</p> : null}
          <div className="cta-row">
            <Link className="bc-button bc-button--primary" href={`/compare?player=${player.batter}`}>
              Compare him →
            </Link>
            <Link className="bc-button" href="/how-it-works">
              How the lenses work
            </Link>
          </div>
        </div>
        <div className="bc-profile-hero__stage">
          <HitterShape layers={[{ lenses, color }]} size={360} pad={30} glow label={`${player.player_name} hitter shape`} />
        </div>
      </section>

      <section className="bc-panel profile-lens-strips">
        <div className="bc-heading">
          <div>
            <span className="kick"><span className="kick__bar" />Against the league</span>
            <h2>Where he sits.</h2>
          </div>
          <p>Each faint dot is another hitter. The dashed line is league average (50).</p>
        </div>
        <div className="lens-strips">
          {LENSES.map((lens) => {
            const value = lenses[lens.key];
            return (
              <div className="lens-strip" key={lens.key}>
                <b>{lens.label}</b>
                <div className="lens-strip__track" aria-hidden="true">
                  {field.map((other) => {
                    const otherValue = lensesOf(other)[lens.key];
                    return otherValue == null ? null : (
                      <span key={other.batter} className="lens-strip__dot" style={{ left: `${otherValue}%` }} />
                    );
                  })}
                  {value != null ? (
                    <span className="lens-strip__me" style={{ left: `${value}%`, background: LENS_COLORS[lens.key] }} />
                  ) : null}
                </div>
                <em style={{ color: LENS_COLORS[lens.key] }}>{percentileValue(value)}</em>
              </div>
            );
          })}
        </div>
        <p className="profile-lens-strips__details">
          Selection {signed(player.shrunk_centered_per_100, 2)} value / 100 · Contact{" "}
          {signed(player.contact_above_expected_per_100_swings, 2)} pp / 100 swings · Damage{" "}
          {signed(player.damage_xwoba_points_above_expected, 2)} xwOBA pts
        </p>
      </section>

      <section className="profile-reading profile-reading--editorial">
        <div className="profile-reading__header">
          <div>
            <span className="eyebrow">The read</span>
            <h2>What the profile shows.</h2>
          </div>
          <Link href="/how-it-works" className="link-arrow">
            Methodology ↗
          </Link>
        </div>

        <div className="profile-reading__grid profile-reading__grid--editorial">
          <article>
            <span>Selection · {percentile(player.selection_context_percentile)}</span>
            <p>{interpretation.selection}</p>
            <small>{percentilePlainEnglish(player.selection_context_percentile)}</small>
          </article>
          <article>
            <span>Contact · {percentile(player.contact_context_percentile)}</span>
            <p>{interpretation.contact}</p>
            <small>{percentilePlainEnglish(player.contact_context_percentile)}</small>
          </article>
          <article>
            <span>Damage · {percentile(player.damage_context_percentile)}</span>
            <p>{interpretation.damage}</p>
            <small>{percentilePlainEnglish(player.damage_context_percentile)}</small>
          </article>
        </div>
      </section>

      <section className="profile-outcome-strip">
        <div>
          <span>wOBA</span>
          <strong>{decimal(player.woba)}</strong>
          <small>{percentile(player.woba_percentile)} pct</small>
        </div>
        <div>
          <span>xwOBA</span>
          <strong>{decimal(player.est_woba)}</strong>
          <small>{percentile(player.xwoba_percentile)} pct</small>
        </div>
        <div>
          <span>RE24 / 100 PA</span>
          <strong>{signed(player.re24_per_100_pa, 2)}</strong>
          <small>{percentile(player.re24_percentile)} pct</small>
        </div>
        <div>
          <span>Season PA</span>
          <strong>{integer(player.season_plate_appearances)}</strong>
          <small>{player.primary_team_2025 ?? "MLB"} exposure</small>
        </div>
      </section>

      <section className="profile-section-intro profile-section-intro--editorial">
        <div>
          <span className="eyebrow">Under the hood</span>
          <h2>Context beside convention.</h2>
        </div>
        <p>
          The supporting measures stay visible so the contextual lenses can be
          checked against familiar outcomes rather than treated as mysterious
          scores.
        </p>
      </section>

      <section className="profile-sections profile-sections--editorial">
        <article className="detail-panel detail-panel--editorial">
          <div className="detail-panel__title">
            <span className="eyebrow">Plate discipline</span>
            <h2>What he chooses to attack.</h2>
          </div>

          <PercentileBar
            label="Chase avoidance"
            help="League-relative ranking for avoiding swings at pitches outside the strike zone."
            value={player.chase_avoidance_percentile}
            detail={`Chase rate ${percentRate(player.statcast_chase_rate)}`}
          />
          <PercentileBar
            label="Selection context"
            help="Decision quality after accounting for pitch and game context."
            value={player.selection_context_percentile}
            detail={`${integer(player.eligible_decisions)} modeled decisions`}
            tone="violet"
          />
        </article>

        <article className="detail-panel detail-panel--editorial">
          <div className="detail-panel__title">
            <span className="eyebrow">Bat-to-ball</span>
            <h2>What happens when he swings.</h2>
          </div>

          <PercentileBar
            label="Contact rate"
            help="How often the hitter made contact when swinging."
            value={player.contact_rate_percentile}
            detail={`Observed contact ${percentRate(player.statcast_contact_rate)}`}
            tone="cyan"
          />
          <PercentileBar
            label="Contact context"
            help="Contact execution relative to the modeled difficulty of the swings taken."
            value={player.contact_context_percentile}
            detail={`${integer(player.swings)} modeled swings`}
            tone="cyan"
          />
        </article>

        <article className="detail-panel detail-panel--editorial">
          <div className="detail-panel__title">
            <span className="eyebrow">Contact quality</span>
            <h2>Damage when contact is made.</h2>
          </div>

          <PercentileBar
            label="xwOBA on contact"
            help="Expected offensive value of batted-ball contact, shown here as a league-relative percentile."
            value={player.xwoba_on_contact_percentile}
            detail={decimal(player.statcast_xwoba_on_contact)}
          />
          <PercentileBar
            label="Barrel rate"
            help="Share of batted balls meeting Statcast barrel quality thresholds."
            value={player.barrel_percentile}
            detail={percentRate(player.statcast_barrel_rate)}
          />
          <PercentileBar
            label="Damage context"
            help="Contact quality relative to the opportunities presented."
            value={player.damage_context_percentile}
            detail={`${integer(player.batted_balls)} batted balls`}
            tone="violet"
          />
        </article>

        <article className="detail-panel detail-panel--editorial">
          <div className="detail-panel__title">
            <span className="eyebrow">Run production</span>
            <h2>Established outcomes.</h2>
          </div>

          <PercentileBar
            label="wOBA"
            help="Weighted On-Base Average, an established offensive outcome metric."
            value={player.woba_percentile}
            detail={decimal(player.woba)}
          />
          <PercentileBar
            label="xwOBA"
            help="Expected wOBA based on Statcast quality-of-contact inputs."
            value={player.xwoba_percentile}
            detail={decimal(player.est_woba)}
          />
          <PercentileBar
            label="RE24 / 100 PA"
            help="Run expectancy change per 100 plate appearances, when available in NorthStar's validation source."
            value={player.re24_percentile}
            detail={signed(player.re24_per_100_pa, 2)}
            tone="cyan"
          />
        </article>
      </section>

      {similar.length ? (
        <section className="bc-section">
          <div className="bc-heading">
            <div>
              <span className="kick"><span className="kick__bar" />Similar shapes</span>
              <h2>Hitters built like him.</h2>
            </div>
            <p>The closest three-lens profiles in the league this season.</p>
          </div>
          <div className="similar-shapes">
            {similar.map(({ other }) => {
              const otherLenses = lensesOf(other);
              const otherType = hitterType(otherLenses);
              const otherColor = otherType ? HITTER_TYPES[otherType].color : "#7c8494";
              return (
                <Link href={`/players/${other.batter}`} className="similar-shape" key={other.batter}>
                  <HitterShape
                    size={120}
                    pad={8}
                    layers={[
                      { lenses, color: "rgba(255,255,255,0.35)" },
                      { lenses: otherLenses, color: otherColor },
                    ]}
                    label={`${other.player_name} shape against ${player.player_name}`}
                  />
                  <b>{other.player_name}</b>
                  <span>{playerTeam(other)} · {otherType ? HITTER_TYPES[otherType].label : "Partial"}</span>
                </Link>
              );
            })}
          </div>
        </section>
      ) : null}

      <div className="profile-disclaimer profile-disclaimer--editorial">
        <span className="status-dot" />
        <p>
          NorthStar axes are contextual diagnostics. This page intentionally
          does not calculate a single overall player score, grade, or
          standalone predictive-skill claim.
        </p>
      </div>
    </div>
  );
}
