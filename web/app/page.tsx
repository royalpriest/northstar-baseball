import Link from "next/link";
import { DugoutCard } from "@/components/broadcast/dugout-card";
import { HitterField } from "@/components/broadcast/hitter-field";
import { HitterShape } from "@/components/broadcast/hitter-shape";
import { OnDeck } from "@/components/broadcast/on-deck";
import { getLeaderboard, getTeamPlayers } from "@/lib/api";
import { percentileValue } from "@/lib/format";
import { HITTER_TYPES, LENS_COLORS, type HitterType, hitterType, lensesOf, playerPa } from "@/lib/shape";
import type { PlayerSummary } from "@/lib/types";

export const dynamic = "force-dynamic";

// Rotate through strong seasons while showing more than one kind of hitter.
function pickFeatured(players: PlayerSummary[], count = 8): PlayerSummary[] {
  const perType: Partial<Record<HitterType, number>> = {};
  const picked: PlayerSummary[] = [];
  const ranked = players
    .filter((player) => (playerPa(player) ?? 0) >= 400 && player.re24_per_100_pa != null)
    .sort((a, b) => (b.re24_per_100_pa ?? 0) - (a.re24_per_100_pa ?? 0));
  for (const player of ranked) {
    const type = hitterType(lensesOf(player));
    if (!type) continue;
    if ((perType[type] ?? 0) >= 3) continue;
    perType[type] = (perType[type] ?? 0) + 1;
    picked.push(player);
    if (picked.length === count) break;
  }
  return picked;
}

function bestOfType(players: PlayerSummary[], type: HitterType) {
  return players
    .filter((player) => hitterType(lensesOf(player)) === type && (playerPa(player) ?? 0) >= 400)
    .sort((a, b) => (b.re24_per_100_pa ?? -99) - (a.re24_per_100_pa ?? -99))[0];
}

const LENS_LINKS = [
  { key: "selection", label: "Selection", question: "Did he swing at the pitches worth swinging at?" },
  { key: "contact", label: "Contact", question: "When he swung, did the bat find the ball?" },
  { key: "damage", label: "Damage", question: "When he connected, how much damage did it do?" },
] as const;

export default async function HomePage() {
  const [all, toronto] = await Promise.all([
    getLeaderboard("all", "re24_per_100_pa", 500, 0),
    getTeamPlayers("TOR", 100),
  ]);

  const players = all.items;
  const featured = pickFeatured(players);
  const slugger = bestOfType(players, "slugger");
  const contact = bestOfType(players, "contact");
  const dugout = toronto.items
    .filter((player) => player.primary_team_2025 === "TOR")
    .sort((a, b) => (playerPa(b) ?? 0) - (playerPa(a) ?? 0))
    .slice(0, 4);

  return (
    <div className="broadcast-home">
      <OnDeck players={featured} />

      <section className="bc-section">
        <div className="bc-heading">
          <div>
            <span className="kick"><span className="kick__bar" />Three lenses</span>
            <h2>Three questions.<br />One shape.</h2>
          </div>
          <p>Every hitter gets a league percentile on each lens. 50 is average. Put the three together and you see how he wins.</p>
        </div>
        <div className="lens-links">
          {LENS_LINKS.map((lens) => (
            <Link href={`/players?lens=${lens.key}`} className={`lens-link lens-link--${lens.key}`} key={lens.key}>
              <i style={{ background: LENS_COLORS[lens.key] }} />
              <b>{lens.label}</b>
              <span>{lens.question}</span>
              <em>See the leaders →</em>
            </Link>
          ))}
        </div>
      </section>

      <section className="bc-section">
        <div className="bc-heading">
          <div>
            <span className="kick"><span className="kick__bar" />The field</span>
            <h2>Every hitter.<br />One picture.</h2>
          </div>
          <p>Across: contact. Up: damage. Click any dot to open that hitter.</p>
        </div>
        <div className="bc-panel">
          <HitterField players={players} />
        </div>
      </section>

      {slugger && contact ? (
        <section className="bc-section">
          <div className="bc-heading">
            <div>
              <span className="kick"><span className="kick__bar" />Head to head</span>
              <h2>Same scale.<br />Clear differences.</h2>
            </div>
            <p>Two of the season&apos;s best, built completely differently.</p>
          </div>
          <div className="bc-panel head-to-head">
            <HitterShape
              size={300}
              pad={22}
              layers={[
                { lenses: lensesOf(slugger), color: HITTER_TYPES.slugger.color },
                { lenses: lensesOf(contact), color: HITTER_TYPES.contact.color },
              ]}
              label={`${slugger.player_name} and ${contact.player_name} overlaid`}
            />
            <div className="head-to-head__rows">
              {LENS_LINKS.map((lens) => {
                const field = `${lens.key}_context_percentile` as const;
                return (
                  <div className="head-to-head__row" key={lens.key}>
                    <b>{lens.label}</b>
                    {[slugger, contact].map((player, index) => {
                      const value = player[field] as number | null | undefined;
                      const color = index === 0 ? HITTER_TYPES.slugger.color : HITTER_TYPES.contact.color;
                      return (
                        <div className="head-to-head__bar" key={player.batter}>
                          <span className="head-to-head__track">
                            {value != null ? <i style={{ width: `${Math.max(2, value)}%`, background: color }} /> : null}
                          </span>
                          <em style={{ color }}>{percentileValue(value)}</em>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
              <div className="head-to-head__legend">
                <span><i style={{ background: HITTER_TYPES.slugger.color }} />{slugger.player_name}</span>
                <span><i style={{ background: HITTER_TYPES.contact.color }} />{contact.player_name}</span>
              </div>
              <Link className="bc-button" href={`/compare?player=${slugger.batter}&player=${contact.batter}`}>
                Build your own comparison →
              </Link>
            </div>
          </div>
        </section>
      ) : null}

      {dugout.length ? (
        <section className="bc-section">
          <div className="bc-heading">
            <div>
              <span className="kick"><span className="kick__bar" />Toronto Blue Jays</span>
              <h2>The dugout.</h2>
            </div>
            <p>
              Tap a card to flip it. <Link href="/blue-jays" className="text-link">Full Blue Jays view →</Link>
            </p>
          </div>
          <div className="dugout">
            {dugout.map((player, index) => (
              <DugoutCard key={player.batter} player={player} order={index + 1} />
            ))}
          </div>
        </section>
      ) : null}

      <p className="bc-footnote">
        NorthStar lenses are descriptive diagnostics from the validated 2025 research pipeline. Hitter types only
        name the shape of a profile; they are not a composite rating.
      </p>
    </div>
  );
}
