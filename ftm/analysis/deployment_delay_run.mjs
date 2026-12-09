/*
Runs the samples from deployment_delay_sample.py through the JS model at each
software R&D deployment delay, and writes per-scenario results and the chart
trajectories for the explorer on epoch.ai.

Every delay reuses the same samples, so each scenario has its own no-delay
baseline. A sample is dropped, and the next one used, if the model throws or if
with no delay AI already does 20% of tasks before the delay comes into force
(the "already ruled out by 2027" rule): that is, by the step at
the start of 2027.

Usage:
  node ftm/analysis/deployment_delay_run.mjs [--n 1000] [--delays 0,3,6,9,12,18,24,36,48,60] [--scalar-only]

Delays are in months. Outputs go to _output_/deployment_delay/ unless --out-dir is given.
*/

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const PROJECT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const MODEL_DIR = path.join(PROJECT_DIR, 'website/src/js');

const SETTINGS = {
  t_start: 2022,
  t_end: 2100,
  // Monthly, so that every whole-month delay is exact (the model rounds delays to whole steps)
  t_step: 1 / 12,
  policy_start: 2027,
  // Drop samples where, with no delay, AI does this share of tasks before the policy starts
  ruled_out_automation: 0.2,
  economy_multiples: [2, 5, 10, 100],
  // Years at which to measure how far the delayed economy lags behind the baseline
  lag_years: Array.from({ length: 14 }, (_, i) => 2030 + 5 * i),
  // Chart trajectories: quarterly over the charted window
  chart_start: 2027,
  chart_end: 2060,
  chart_step: 0.25,
};

function parseArgs(argv) {
  const args = {
    n: 1000,
    delays: [0, 3, 6, 9, 12, 18, 24, 36, 48, 60],
    display: 30,
    scalarOnly: false,
    threads: Math.max(1, os.availableParallelism() - 1),
    samples: path.join(PROJECT_DIR, '_output_/deployment_delay/samples.json'),
    outDir: path.join(PROJECT_DIR, '_output_/deployment_delay'),
  };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const value = () => argv[++i];
    if (flag === '--n') args.n = Number(value());
    else if (flag === '--delays') args.delays = value().split(',').map(Number);
    else if (flag === '--display') args.display = Number(value());
    else if (flag === '--scalar-only') args.scalarOnly = true;
    else if (flag === '--threads') args.threads = Number(value());
    else if (flag === '--samples') args.samples = value();
    else if (flag === '--out-dir') args.outDir = value();
    else throw new Error(`Unknown argument ${flag}`);
  }
  if (!args.delays.includes(0)) throw new Error('--delays must include 0, the baseline');
  return args;
}

// -----------------------------------------------------------------------------
// Model (runs in the workers)
// -----------------------------------------------------------------------------

function loadModel() {
  const context = vm.createContext({ console, Math });
  // Browser scripts that define globals; utils.js supplies the model's override and cheap_deep_copy
  for (const file of ['utils.js', 'ftm/nj.js', 'ftm/ftm.js', 'ftm/bridge.js']) {
    vm.runInContext(fs.readFileSync(path.join(MODEL_DIR, file), 'utf8'), context, { filename: file });
  }
  return vm.runInContext('({ ftm, bridge })', context);
}

function simulate(model, sample, delayMonths) {
  const params = model.bridge.transform_python_to_js_params(sample);
  Object.assign(params, {
    t_start: SETTINGS.t_start,
    t_end: SETTINGS.t_end,
    t_step: SETTINGS.t_step,
    software_rnd_deployment_delay: delayMonths / 12,
    software_rnd_deployment_delay_start: SETTINGS.policy_start,
  });
  const sim = model.ftm.run_simulation(params);
  return {
    times: sim.timesteps.map((_, i) => sim.index_to_time(i)),
    automation: Array.from(sim.frac_tasks_automated_goods),
    gwp: sim.states.map((state) => state.gwp),
    automation20: nullIfNaN(sim.timeline_metrics['automation_gns_20%']),
    automation100: nullIfNaN(sim.timeline_metrics['automation_gns_100%']),
  };
}

function nullIfNaN(x) {
  return Number.isNaN(x) ? null : x;
}

function indexOfTime(t) {
  return Math.round((t - SETTINGS.t_start) / SETTINGS.t_step);
}

// First time the series reaches the threshold, interpolated between steps; null if it never does
function timeWhenReaches(times, series, threshold, fromIndex = 0) {
  for (let i = Math.max(fromIndex, 1); i < series.length; i++) {
    if (series[i] >= threshold) {
      if (series[i - 1] >= threshold) return times[i - 1];
      const frac = (threshold - series[i - 1]) / (series[i] - series[i - 1]);
      return times[i - 1] + frac * (times[i] - times[i - 1]);
    }
  }
  return null;
}

function scenarioResult(run) {
  const policyIdx = indexOfTime(SETTINGS.policy_start);
  const gwp2027 = run.gwp[policyIdx];
  const economyReaches = {};
  for (const m of SETTINGS.economy_multiples) {
    economyReaches[m] = timeWhenReaches(run.times, run.gwp, m * gwp2027, policyIdx);
  }
  return {
    automation20: run.automation20,
    automation100: run.automation100,
    economyReaches,
  };
}

// How many years behind the baseline the delayed economy is at each lag year
function economyLags(baseline, delayed) {
  const lags = {};
  for (const year of SETTINGS.lag_years) {
    const target = baseline.gwp[indexOfTime(year)];
    const reached = timeWhenReaches(delayed.times, delayed.gwp, target, indexOfTime(SETTINGS.policy_start));
    lags[year] = reached === null ? null : round(reached - year, 3);
  }
  return lags;
}

function trajectory(run) {
  const policyIdx = indexOfTime(SETTINGS.policy_start);
  const gwp2027 = run.gwp[policyIdx];
  const automation = [];
  const economy = [];
  for (let t = SETTINGS.chart_start; t <= SETTINGS.chart_end + 1e-9; t += SETTINGS.chart_step) {
    const i = indexOfTime(t);
    automation.push(round(run.automation[i], 4));
    economy.push(significant(run.gwp[i] / gwp2027, 4));
  }
  return { automation, economy };
}

function round(x, digits) {
  return Number(x.toFixed(digits));
}

function significant(x, digits) {
  return Number(x.toPrecision(digits));
}

function runSample(model, sample, delays, withTrajectories) {
  let baseline;
  try {
    baseline = simulate(model, sample, 0);
  } catch (e) {
    return { status: 'error', error: String(e) };
  }

  if (baseline.automation20 !== null && baseline.automation20 <= SETTINGS.policy_start) {
    return { status: 'ruled_out' };
  }

  const byDelay = {};
  const trajectories = {};
  for (const delay of delays) {
    let run;
    try {
      run = delay === 0 ? baseline : simulate(model, sample, delay);
    } catch (e) {
      return { status: 'error', error: `delay ${delay}: ${e}` };
    }
    byDelay[delay] = scenarioResult(run);
    if (delay !== 0) byDelay[delay].economyLags = economyLags(baseline, run);
    if (withTrajectories) trajectories[delay] = trajectory(run);
  }

  return { status: 'ok', byDelay, trajectories };
}

function workerMain() {
  const model = loadModel();
  const { samples, delays, withTrajectories } = workerData;
  for (const { index, sample } of samples) {
    parentPort.postMessage({ index, ...runSample(model, sample, delays, withTrajectories) });
  }
}

// -----------------------------------------------------------------------------
// Orchestration (main thread)
// -----------------------------------------------------------------------------

async function runAll(samples, args, offset) {
  const results = new Array(samples.length);
  const chunks = Array.from({ length: args.threads }, () => []);
  samples.forEach((sample, i) => chunks[i % args.threads].push({ index: offset + i, sample }));

  let done = 0;
  const started = Date.now();
  await Promise.all(chunks.filter((c) => c.length).map((chunk) => new Promise((resolve, reject) => {
    const worker = new Worker(fileURLToPath(import.meta.url), {
      workerData: { samples: chunk, delays: args.delays, withTrajectories: !args.scalarOnly },
    });
    worker.on('message', (message) => {
      results[message.index - offset] = message;
      done++;
      if (done % 100 === 0) {
        console.log(`${offset + done} samples (${((Date.now() - started) / 1000).toFixed(0)} s)`);
      }
    });
    worker.on('error', reject);
    worker.on('exit', (code) => (code === 0 ? resolve() : reject(new Error(`Worker exited with ${code}`))));
  })));
  return results;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const input = JSON.parse(fs.readFileSync(args.samples, 'utf8'));

  // Keep the first n usable samples, in sample order, so the result doesn't depend on thread scheduling.
  // Run them in batches, so samples past the nth usable one aren't run at every delay.
  const kept = [];
  const counts = { ok: 0, ruled_out: 0, error: 0 };
  const errors = [];
  const batchSize = args.threads * 25;
  for (let offset = 0; offset < input.samples.length && kept.length < args.n; offset += batchSize) {
    const batch = input.samples.slice(offset, offset + batchSize);
    const results = await runAll(batch, args, offset);
    for (const result of results) {
      if (kept.length >= args.n) break;
      counts[result.status]++;
      if (result.status === 'ok') kept.push(result);
      if (result.status === 'error') errors.push({ sample: result.index, error: result.error });
    }
  }
  if (kept.length < args.n) {
    throw new Error(`Only ${kept.length} usable samples out of ${input.samples.length}; sample more with deployment_delay_sample.py`);
  }

  const meta = {
    generated: new Date().toISOString().slice(0, 10),
    seed: input.seed,
    ftm_commit: input.ftm_commit,
    sheet_sources: input.sheet_sources,
    settings: { ...SETTINGS, delays_months: args.delays },
    samples_examined: counts.ok + counts.ruled_out + counts.error,
    samples_ruled_out: counts.ruled_out,
    samples_failed: counts.error,
    scenarios: kept.length,
  };

  fs.mkdirSync(args.outDir, { recursive: true });
  const scenarios = kept.map((r) => ({ sample: r.index, byDelay: r.byDelay }));
  fs.writeFileSync(path.join(args.outDir, 'scenarios.json'), JSON.stringify({ meta, errors, scenarios }));

  if (!args.scalarOnly) {
    const display = kept.slice(0, args.display);
    const trajectoryDir = path.join(args.outDir, 'trajectories');
    fs.mkdirSync(trajectoryDir, { recursive: true });
    for (const delay of args.delays) {
      const file = {
        delayMonths: delay,
        start: SETTINGS.chart_start,
        step: SETTINGS.chart_step,
        scenarios: display.map((r) => ({
          sample: r.index,
          automation20: r.byDelay[delay].automation20,
          automation100: r.byDelay[delay].automation100,
          ...r.trajectories[delay],
        })),
      };
      fs.writeFileSync(path.join(trajectoryDir, `delay-${delay}.json`), JSON.stringify(file));
    }
  }

  console.log(JSON.stringify({ ...meta, sheet_sources: undefined, settings: undefined }, null, 2));
}

if (isMainThread) {
  await main();
} else {
  workerMain();
}
