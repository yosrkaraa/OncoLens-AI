import { ChevronLeft, ChevronRight } from "lucide-react";
import { memo } from "react";

const features = {
  radius: [
    "Radius",
    "Average distance from the center of the nucleus to points on its outline.",
  ],
  texture: [
    "Texture",
    "Variation in gray levels inside the nucleus. The squares represent sampled intensities.",
  ],
  perimeter: [
    "Perimeter",
    "Total distance around the nucleus, including the inward curves.",
  ],
  area: ["Area", "The amount of space enclosed by the nuclear outline."],
  smoothness: [
    "Smoothness",
    "How much the radius changes between neighboring points on the outline.",
  ],
  compactness: [
    "Compactness",
    "Compares the squared perimeter with the enclosed area. An irregular outline adds length.",
  ],
  concavity: [
    "Concavity",
    "How deeply the outline curves inward. The shaded gap shows one indentation.",
  ],
  concave_points: [
    "Concave points",
    "Counts inward-curving portions of the outline. The dots mark examples.",
  ],
  symmetry: [
    "Symmetry",
    "How closely the two sides of the nucleus match across an axis.",
  ],
  fractal_dimension: [
    "Fractal dimension",
    "How much detail the outline reveals when traced at a finer scale.",
  ],
};
type Feature = keyof typeof features;

// Fixed geometry for teaching. No measured values are used to draw the nucleus.
const outline =
  "M84 92 C97 48 139 34 173 47 C196 56 203 29 237 39 C268 47 286 78 273 108 C257 142 313 143 286 190 C269 222 238 205 217 230 C191 258 139 244 124 218 C108 191 81 215 65 177 C50 140 84 134 84 92 Z";
const rays = [
  [84, 92],
  [173, 47],
  [237, 39],
  [273, 108],
  [286, 190],
  [217, 230],
  [124, 218],
  [65, 177],
];
const nearby = [
  [237, 39],
  [248, 43],
  [258, 49],
  [267, 58],
  [273, 69],
];
const flecks = Array.from({ length: 145 }, (_, i) => ({
  x: 56 + ((i * 131.3) % 244),
  y: 33 + ((i * i * 3.71) % 218),
  r: 0.7 + ((i * 3.83) % 3.5),
}));

function Overlay({ feature }: { feature: Feature }) {
  const line = (x: number, y: number, i: number) => (
    <g key={i}>
      <path
        d={`M177 142 L${x} ${y}`}
        strokeWidth={i === 0 ? 3 : 1.7}
        opacity={i === 0 ? 1 : 0.74}
      />
      <circle cx={x} cy={y} r={3.5} fill="#ffbedd" />
    </g>
  );
  switch (feature) {
    case "radius":
    case "smoothness":
      return (
        <>
          {(feature === "radius" ? rays : nearby).map(([x, y], i) =>
            line(x, y, i),
          )}
          <circle cx="177" cy="142" r="5" fill="#881659" />
          {feature === "smoothness" && (
            <path d="M237 39 Q264 46 273 69" stroke="#ffde75" strokeWidth="5" />
          )}
        </>
      );
    case "texture":
      return (
        <>
          {Array.from({ length: 25 }, (_, i) => (
            <rect
              key={i}
              x={125 + (i % 5) * 21}
              y={90 + Math.floor(i / 5) * 21}
              width="20"
              height="20"
              rx="3"
              strokeWidth="1"
              fill={`hsl(0 0% ${20 + ((i * 37) % 70)}%)`}
            />
          ))}
        </>
      );
    case "perimeter":
      return <path d={outline} strokeWidth="5" className="trace-nucleus" />;
    case "area":
    case "compactness":
      return (
        <path
          d={outline}
          fill="url(#area-hatch)"
          strokeWidth={feature === "area" ? 2 : 6}
          stroke={feature === "area" ? "white" : "#ffe491"}
        />
      );
    case "concavity":
      return (
        <>
          <path
            d="M278 83 Q278 97 273 108 C257 142 313 143 286 190 L295 157 Z"
            fill="#ffb5d5"
            stroke="#992264"
            strokeWidth="2"
            strokeDasharray="4 4"
          />
          <path d="M273 108 C257 142 313 143 286 190" strokeWidth="5" />
          <path d="M309 104 L276 121" stroke="#982368" />
          <circle cx="271" cy="123" r="5" fill="#fb3181" />
        </>
      );
    case "concave_points":
      return (
        <>
          {[
            [188, 49],
            [271, 123],
            [229, 220],
            [108, 205],
            [82, 111],
          ].map(([x, y]) => (
            <circle
              key={x}
              cx={x}
              cy={y}
              r="6"
              fill="#d30b65"
              strokeWidth="3"
            />
          ))}
        </>
      );
    case "symmetry":
      return (
        <>
          <path
            d={outline}
            transform="translate(354 0) scale(-1 1)"
            stroke="#ffdf79"
            fill="#ffc6d92b"
            strokeDasharray="6 4"
          />
          <path d="M177 24V258" stroke="#8a1b6e" strokeWidth="5" />
          <path d="M177 24V258" strokeDasharray="5 5" />
        </>
      );
    case "fractal_dimension":
      return (
        <>
          <path
            d="M84 92 L118 52 L173 47 L237 39 L279 77 L273 108"
            strokeDasharray="6 4"
            stroke="#ffdf79"
          />
          <path
            d="M84 92 C97 48 139 34 173 47 C196 56 203 29 237 39 C268 47 286 78 273 108"
            strokeWidth="4"
            className="trace-nucleus"
          />
        </>
      );
  }
}

const Nucleus = memo(function Nucleus({ feature }: { feature: Feature }) {
  return (
    <svg
      className="nucleus-art"
      viewBox="0 0 360 280"
      role="img"
      aria-label={
        features[feature][0] + " highlighted on an illustrative cell nucleus"
      }
    >
      <defs>
        <radialGradient id="nuclear-fill" cx="36%" cy="26%" r="79%">
          <stop stopColor="#fc8fc0" />
          <stop offset=".47" stopColor="#c53c91" />
          <stop offset=".89" stopColor="#64217f" />
          <stop offset="1" stopColor="#a347aa" />
        </radialGradient>
        <radialGradient id="grain" cx="35%" cy="26%" r="75%">
          <stop stopColor="#ffcae4" />
          <stop offset=".55" stopColor="#df589e" />
          <stop offset="1" stopColor="#7f1c79" />
        </radialGradient>
        <clipPath id="nuclear-mask">
          <path d={outline} />
        </clipPath>
        <pattern
          id="area-hatch"
          width="9"
          height="9"
          patternUnits="userSpaceOnUse"
          patternTransform="rotate(38)"
        >
          <rect width="9" height="9" fill="#ff74b4" opacity=".56" />
          <path d="M0 0V9" stroke="white" strokeWidth="3" opacity=".66" />
        </pattern>
      </defs>
      <g className="cell-aura" stroke="#e588bf" strokeWidth="1.2">
        <path
          fill="#fac3df55"
          d="M16 128C40 1 118 30 177 13S375 55 331 151S268 277 146 267S-8 216 16 128Z"
        />
        <path
          fill="#cda0ee33"
          d="M29 100 C51 34 135 18 193 22 S354 54 332 142 S243 270 172 265 S-3 193 29 100Z"
        />
        {[
          [49, 121],
          [300, 219],
          [300, 74],
          [53, 197],
          [117, 29],
          [309, 128],
          [86, 222],
          [232, 250],
        ].map(([x, y], i) => (
          <circle
            key={y}
            cx={x}
            cy={y}
            r={3 + (i % 3) * 2}
            fill="url(#grain)"
            opacity=".65"
          />
        ))}
      </g>
      <path
        d={outline}
        fill="url(#nuclear-fill)"
        stroke="#c25fa7"
        strokeWidth="9"
      />
      <g clipPath="url(#nuclear-mask)">
        <g className="chromatin">
          {flecks.map(({ x, y, r }, i) => (
            <circle
              key={i}
              cx={x}
              cy={y}
              r={r}
              fill={i % 3 === 0 ? "#ffe5f4" : "#490e63"}
              opacity={0.12 + (i % 5) * 0.055}
            />
          ))}
          {[
            [124, 112, 17],
            [219, 165, 27],
            [153, 191, 11],
            [228, 83, 9],
          ].map(([x, y, r]) => (
            <circle
              key={x}
              cx={x}
              cy={y}
              r={r}
              fill="url(#grain)"
              opacity=".7"
              stroke="#ffd4e689"
            />
          ))}
        </g>
        <path
          d={outline}
          stroke="#ffb7db"
          fill="none"
          opacity=".32"
          strokeWidth="14"
        />
      </g>
      <path d={outline} stroke="#ffd8ef" fill="none" strokeWidth="2" />
      <g
        key={feature}
        className="cell-overlay"
        stroke="white"
        fill="none"
        strokeLinecap="round"
        strokeLinejoin="round"
        strokeWidth="2.3"
      >
        <Overlay feature={feature} />
      </g>
    </svg>
  );
});

export function CellGuide({
  names,
  selected,
  select,
}: {
  names: string[];
  selected: number;
  select: (index: number) => void;
}) {
  const name = names[selected];
  const feature = name.replace(/_(mean|se|worst)$/, "") as Feature;
  const [title, description] = features[feature];
  return (
    <aside
      className="cell-guide"
      aria-label="Nuclear morphology guide"
      data-feature={name}
    >
      <Nucleus feature={feature} />
      <div className="guide-copy">
        <div className="guide-heading">
          <h3>{title}</h3>
          <button
            type="button"
            aria-label="Previous characteristic"
            onClick={() => select((selected + 9) % 10)}
          >
            <ChevronLeft />
          </button>
          <button
            type="button"
            aria-label="Next characteristic"
            onClick={() => select((selected + 1) % 10)}
          >
            <ChevronRight />
          </button>
        </div>
        <p aria-live="polite" aria-atomic="true">
          <span className="sr-only">{title}. </span>
          {description}
        </p>
      </div>
      <div className="guide-note">
        Educational illustration · Not an actual tumor reconstruction
      </div>
    </aside>
  );
}
