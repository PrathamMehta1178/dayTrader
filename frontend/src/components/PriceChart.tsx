// 1-minute candles + session VWAP + horizontal levels (entry/stop/target/opening range)
// + a marker at the moment the proposal was made. Uses TradingView's open-source
// lightweight-charts. The time axis is shown in New York time.
import {
  CandlestickSeries,
  ColorType,
  LineSeries,
  LineStyle,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type UTCTimestamp,
} from "lightweight-charts";
import { useEffect, useRef } from "react";
import type { BarsResponse, Level } from "../api/types";

const LEVEL_STYLE: Record<string, { color: string; style: LineStyle; title: string }> = {
  entry: { color: "#2563eb", style: LineStyle.Solid, title: "entry" },
  stop: { color: "#dc2626", style: LineStyle.Solid, title: "stop" },
  target: { color: "#16a34a", style: LineStyle.Solid, title: "target" },
  or_high: { color: "#8b8b8b", style: LineStyle.Dashed, title: "OR high" },
  or_low: { color: "#8b8b8b", style: LineStyle.Dashed, title: "OR low" },
};

/** Seconds to add to a UTC unix time so the chart (which renders UTC) shows New York wall time. */
export function etOffsetSeconds(unix: number): number {
  const d = new Date(unix * 1000);
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York",
    hourCycle: "h23",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).formatToParts(d);
  const get = (t: string) => Number(parts.find((p) => p.type === t)?.value);
  const wall = Date.UTC(get("year"), get("month") - 1, get("day"), get("hour"), get("minute"), get("second"));
  return Math.round((wall - d.getTime()) / 1000);
}

function palette(dark: boolean) {
  return dark
    ? { bg: "#151a21", text: "#c9d1d9", grid: "#232a33", vwap: "#f59e0b" }
    : { bg: "#ffffff", text: "#1f2328", grid: "#eef0f3", vwap: "#d97706" };
}

export function levelTitle(l: Level): string {
  return LEVEL_STYLE[l.name]?.title ?? l.name;
}

export default function PriceChart({ data, side }: { data: BarsResponse; side: string }) {
  const el = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!el.current || data.bars.length === 0) return;
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    const colors = () => palette(!!mq?.matches);
    const c0 = colors();
    const off = etOffsetSeconds(data.bars[0].time);
    const t = (unix: number) => (unix + off) as UTCTimestamp;

    const chart: IChartApi = createChart(el.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: c0.bg }, textColor: c0.text, attributionLogo: true },
      grid: { vertLines: { color: c0.grid }, horzLines: { color: c0.grid } },
      timeScale: { timeVisible: true, secondsVisible: false },
      rightPriceScale: { scaleMargins: { top: 0.1, bottom: 0.1 } },
    });
    const candles = chart.addSeries(CandlestickSeries, {
      upColor: "#16a34a",
      downColor: "#dc2626",
      borderVisible: false,
      wickUpColor: "#16a34a",
      wickDownColor: "#dc2626",
    });
    candles.setData(data.bars.map((b) => ({ time: t(b.time), open: b.open, high: b.high, low: b.low, close: b.close })));

    const vwap = chart.addSeries(LineSeries, {
      color: c0.vwap,
      lineWidth: 2,
      title: "VWAP",
      priceLineVisible: false,
      lastValueVisible: false,
    });
    vwap.setData(data.bars.filter((b) => b.vwap != null).map((b) => ({ time: t(b.time), value: b.vwap as number })));

    for (const l of data.levels) {
      const s = LEVEL_STYLE[l.name] ?? { color: "#8b8b8b", style: LineStyle.Dotted, title: l.name };
      candles.createPriceLine({ price: l.price, color: s.color, lineStyle: s.style, lineWidth: 1, axisLabelVisible: true, title: s.title });
    }

    if (data.proposal_time != null) {
      // snap to the bar that contains the proposal time
      const pt = data.proposal_time;
      const bar = [...data.bars].reverse().find((b) => b.time <= pt) ?? data.bars[0];
      const long = side.toLowerCase() === "long";
      createSeriesMarkers(candles, [
        {
          time: t(bar.time),
          position: long ? "belowBar" : "aboveBar",
          shape: long ? "arrowUp" : "arrowDown",
          color: "#2563eb",
          text: "proposed",
        },
      ]);
    }
    chart.timeScale().fitContent();

    const onScheme = () => {
      const c = colors();
      chart.applyOptions({
        layout: { background: { type: ColorType.Solid, color: c.bg }, textColor: c.text },
        grid: { vertLines: { color: c.grid }, horzLines: { color: c.grid } },
      });
      vwap.applyOptions({ color: c.vwap });
    };
    mq?.addEventListener?.("change", onScheme);
    return () => {
      mq?.removeEventListener?.("change", onScheme);
      chart.remove();
    };
  }, [data, side]);

  return (
    <figure className="chart-wrap">
      <div ref={el} className="chart" role="img" aria-label={`${data.symbol} 1-minute chart for ${data.session_date} with VWAP and trade levels`} />
      <figcaption className="legend">
        <span className="lg lg-vwap">VWAP</span>
        {data.levels.map((l) => (
          <span key={l.name} className={`lg lg-${l.name}`}>
            {levelTitle(l)} {l.price.toFixed(2)}
            {l.source === "computed" ? "*" : ""}
          </span>
        ))}
        <span className="muted small">
          {data.session_date} · {data.feed.toUpperCase()} feed · times ET
          {data.levels.some((l) => l.source === "computed") ? " · *computed from bars" : ""}
        </span>
      </figcaption>
    </figure>
  );
}
