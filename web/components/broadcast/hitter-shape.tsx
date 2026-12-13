import { hasFullShape, type Lenses } from "@/lib/shape";

type Layer = { lenses: Lenses; color: string };

type Props = {
  layers: Layer[];
  size: number;
  pad?: number;
  glow?: boolean;
  dots?: boolean;
  label?: string;
  className?: string;
};

// Axes: top = selection, bottom-right = damage, bottom-left = contact.
const ANGLES = [-90, 30, 150].map((deg) => (deg * Math.PI) / 180);

export function shapeGeometry(size: number, pad: number) {
  const r = size / 2 - pad;
  const cx = size / 2;
  const cy = size / 2 + r * 0.18;
  const point = (axis: number, value: number): [number, number] => [
    cx + Math.cos(ANGLES[axis]) * r * value,
    cy + Math.sin(ANGLES[axis]) * r * value,
  ];
  return { cx, cy, r, point };
}

export function HitterShape({ layers, size, pad = 10, glow = false, dots, label, className }: Props) {
  const { cx, cy, point } = shapeGeometry(size, pad);
  const ring = (v: number) => [0, 1, 2].map((i) => point(i, v).join(",")).join(" ");
  const showDots = dots ?? size > 150;
  const strokeWidth = size > 200 ? 2.5 : 1.6;

  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox={`0 0 ${size} ${size}`}
      role="img"
      aria-label={label ?? "Hitter shape: selection, contact and damage percentiles"}
    >
      {glow ? (
        <defs>
          <filter id={`shape-glow-${size}`} x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation={size / 40} />
          </filter>
        </defs>
      ) : null}
      {[1, 0.75, 0.5, 0.25].map((v) => (
        <polygon
          key={v}
          points={ring(v)}
          fill={v === 1 ? "rgba(255,255,255,.02)" : "none"}
          stroke={`rgba(255,255,255,${v === 0.5 ? 0.16 : 0.07})`}
          strokeDasharray={v === 0.5 ? "4 5" : undefined}
        />
      ))}
      {[0, 1, 2].map((i) => {
        const [x, y] = point(i, 1);
        return <line key={i} x1={cx} y1={cy} x2={x} y2={y} stroke="rgba(255,255,255,.08)" />;
      })}
      {layers.map(({ lenses, color }, layer) => {
        if (!hasFullShape(lenses)) return null;
        const values = [lenses.selection, lenses.damage, lenses.contact].map((v) => Math.max(0.05, v / 100));
        const points = values.map((v, i) => point(i, v).join(",")).join(" ");
        return (
          <g key={layer} className="hitter-shape__layer">
            {glow && layer === 0 ? (
              <polygon points={points} fill={color} opacity={0.55} filter={`url(#shape-glow-${size})`} />
            ) : null}
            <polygon
              points={points}
              fill={color}
              fillOpacity={layers.length > 1 ? 0.12 : 0.22}
              stroke={color}
              strokeWidth={strokeWidth}
              strokeLinejoin="round"
            />
            {showDots
              ? values.map((v, i) => {
                  const [x, y] = point(i, v);
                  return (
                    <circle key={i} cx={x} cy={y} r={size > 300 ? 6 : 4} fill="#06080c" stroke={color} strokeWidth={2.5} />
                  );
                })
              : null}
          </g>
        );
      })}
    </svg>
  );
}
