/*
Summarizes the per-scenario results of deployment_delay_run.mjs into the
headline numbers and tradeoff curve of the explorer on epoch.ai.

Every number is a difference between two runs of the same scenario (with and
without the delay), summarized across scenarios as a median and a 10th-90th
percentile range.

A scenario counts for a metric only if, with no delay, it reaches the milestone
by the end of the simulation. When the delayed run doesn't reach it, the
difference is censored: it is at least the time left in the simulation. Censored
differences are sorted as if infinite, and a quantile is marked inexact when it
would change with the censored differences at their lower bounds instead.

Usage:
  node ftm/analysis/deployment_delay_summarize.mjs [--in _output_/deployment_delay/scenarios.json] [--out .../summary.json]
*/

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const PROJECT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const QUANTILES = { p10: 0.1, median: 0.5, p90: 0.9 };

function parseArgs(argv) {
  const args = {
    in: path.join(PROJECT_DIR, '_output_/deployment_delay/scenarios.json'),
    out: path.join(PROJECT_DIR, '_output_/deployment_delay/summary.json'),
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--in') args.in = argv[++i];
    else if (argv[i] === '--out') args.out = argv[++i];
    else throw new Error(`Unknown argument ${argv[i]}`);
  }
  return args;
}

// Each metric returns, for one scenario, null when it doesn't apply (the baseline never reaches the milestone),
// or the delayed-minus-baseline difference: { value } or { atLeast } when censored
function differenceInYears(baseline, delayed, tEnd) {
  if (baseline === null) return null;
  if (delayed === null) return { atLeast: tEnd - baseline };
  return { value: delayed - baseline };
}

function metricDefinitions(economyMultiples) {
  const metrics = {
    fullAutomation: {
      label: 'How much later AI can do all tasks (years)',
      difference: (base, delayed, tEnd) => differenceInYears(base.automation100, delayed.automation100, tEnd),
    },
    transition: {
      label: 'How much longer AI takes to go from 20% to 100% of tasks (years)',
      difference: (base, delayed, tEnd) => {
        if (base.automation20 === null || base.automation100 === null) return null;
        const baseLength = base.automation100 - base.automation20;
        // A delayed run that doesn't reach 20% by the end can't be bounded more tightly than this
        if (delayed.automation20 === null) return { atLeast: 0 };
        if (delayed.automation100 === null) return { atLeast: tEnd - delayed.automation20 - baseLength };
        return { value: delayed.automation100 - delayed.automation20 - baseLength };
      },
    },
  };
  for (const m of economyMultiples) {
    metrics[`economy${m}x`] = {
      label: `How much later the economy reaches ${m} times its 2027 size (years)`,
      difference: (base, delayed, tEnd) => differenceInYears(base.economyReaches[m], delayed.economyReaches[m], tEnd),
    };
  }
  return metrics;
}

function quantile(sorted, q) {
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (sorted[upper] === Infinity) return Infinity;
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

function summarize(differences, scenarioCount) {
  const applicable = differences.filter((d) => d !== null);
  // Censored differences at infinity give an upper bound on each quantile, and at their lower bounds a lower bound
  const upper = applicable.map((d) => ('value' in d ? d.value : Infinity)).sort((a, b) => a - b);
  const lower = applicable.map((d) => ('value' in d ? d.value : d.atLeast)).sort((a, b) => a - b);

  const summary = {
    scenarios: applicable.length,
    shareOfScenarios: round(applicable.length / scenarioCount, 3),
    censored: applicable.filter((d) => 'atLeast' in d).length,
  };
  for (const [name, q] of Object.entries(QUANTILES)) {
    const value = applicable.length ? quantile(upper, q) : null;
    if (value === null || value === Infinity) {
      summary[name] = null;
      summary[`${name}Exact`] = false;
    } else {
      summary[name] = round(value, 2);
      summary[`${name}Exact`] = round(quantile(lower, q), 2) === summary[name];
    }
  }
  return summary;
}

function round(x, digits) {
  return Number(x.toFixed(digits));
}

function median(values) {
  const sorted = values.filter((v) => v !== null).sort((a, b) => a - b);
  return sorted.length ? round(quantile(sorted, 0.5), 2) : null;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const { meta, scenarios } = JSON.parse(fs.readFileSync(args.in, 'utf8'));
  const { delays_months: delays, economy_multiples: economyMultiples, lag_years: lagYears, t_end: tEnd } = meta.settings;
  const metrics = metricDefinitions(economyMultiples);

  const summary = {
    meta: {
      generated: meta.generated,
      ftm_commit: meta.ftm_commit,
      seed: meta.seed,
      scenarios: meta.scenarios,
      samples_examined: meta.samples_examined,
      samples_ruled_out: meta.samples_ruled_out,
      samples_failed: meta.samples_failed,
      policy_start: meta.settings.policy_start,
      t_end: tEnd,
    },
    delaysMonths: delays,
    baseline: {
      reachesFullAutomation: share(scenarios, (s) => s.byDelay[0].automation100 !== null),
      reachesEconomy: Object.fromEntries(economyMultiples.map((m) => [
        m, share(scenarios, (s) => s.byDelay[0].economyReaches[m] !== null),
      ])),
    },
    metrics: {},
    // Median years the delayed economy lags behind the baseline, by calendar year, to check whether the gap grows
    economyLagByYear: {},
  };

  for (const [id, metric] of Object.entries(metrics)) {
    summary.metrics[id] = { label: metric.label, byDelay: {} };
    for (const delay of delays) {
      const differences = scenarios.map((s) => metric.difference(s.byDelay[0], s.byDelay[delay], tEnd));
      summary.metrics[id].byDelay[delay] = summarize(differences, scenarios.length);
    }
  }

  for (const delay of delays.filter((d) => d !== 0)) {
    summary.economyLagByYear[delay] = Object.fromEntries(lagYears.map((year) => [
      year, median(scenarios.map((s) => s.byDelay[delay].economyLags[year])),
    ]));
  }

  fs.writeFileSync(args.out, JSON.stringify(summary, null, 1));
  console.log(`Wrote ${args.out}`);
}

function share(scenarios, predicate) {
  return round(scenarios.filter(predicate).length / scenarios.length, 3);
}

main();
