import Link from "next/link";
import { getLeaderboard } from "@/lib/api";
import { signed } from "@/lib/format";
import type { LeaderboardItem } from "@/lib/types";

// The ticker is decoration: if the API is unavailable the rest of the page still renders.
export async function Ticker() {
  let items: LeaderboardItem[] = [];
  try {
    items = (await getLeaderboard("all", "re24_per_100_pa", 10, 300)).items;
  } catch {
    return null;
  }
  if (!items.length) return null;

  const run = items.map((player, index) => (
    <Link key={player.batter} href={`/players/${player.batter}`} className="ticker__item">
      <span className="ticker__rank">{String(index + 1).padStart(2, "0")}</span>
      <b>{player.player_name.toUpperCase()}</b>
      <span>{player.primary_team_2025 ?? "MLB"}</span>
      <span className="ticker__up">▲ {signed(player.re24_per_100_pa, 2)}</span>
    </Link>
  ));

  return (
    <div className="ticker" aria-label="Runs added leaders, per 100 plate appearances">
      <span className="ticker__label">
        <i aria-hidden="true" />
        2025 · RE24 / 100 PA
      </span>
      <div className="ticker__window">
        <div className="ticker__track">
          {run}
          <span aria-hidden="true" className="ticker__copy">{run}</span>
        </div>
      </div>
    </div>
  );
}
