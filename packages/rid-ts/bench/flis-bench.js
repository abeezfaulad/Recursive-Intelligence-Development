import { performance } from "node:perf_hooks";
import os from "node:os";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { computeFlis } from "../src/index.js";

function buildCase(n) {
  const interventions = Array.from({ length: n }, (_, index) => "v" + String(index).padStart(3, "0"));
  const coalitionLosses = [];
  for (let mask = 0; mask < 2 ** n; mask += 1) {
    const selected = [];
    for (let index = 0; index < n; index += 1) {
      if ((mask & (1 << index)) !== 0) selected.push(index);
    }
    const coalition = selected.map((index) => interventions[index]);
    const singletonGain = selected.reduce((total, index) => total + 3 * index + 1, 0);
    let pairCost = 0;
    for (let position = 0; position < selected.length; position += 1) {
      for (let other = position + 1; other < selected.length; other += 1) {
        pairCost += (selected[position] + selected[other]) % 5;
      }
    }
    coalitionLosses.push({ coalition, loss: 1_000_000 - singletonGain + pairCost });
  }
  return { interventions, coalitionLosses };
}

function percentile95(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(0.95 * sorted.length) - 1)];
}

function parseOption(name, fallback) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? Number(process.argv[index + 1]) : fallback;
}

const maxN = parseOption("--max-n", 12);
const iterations = parseOption("--iterations", 11);
const warmups = parseOption("--warmups", 3);
if (!Number.isInteger(maxN) || maxN < 1 || maxN > 20
  || !Number.isInteger(iterations) || iterations < 3
  || !Number.isInteger(warmups) || warmups < 0) {
  throw new Error("require 1 <= max-n <= 20, iterations >= 3, warmups >= 0");
}

const cases = [];
for (const n of [2, 4, 6, 8, 10, 12, 14, 16, 18, 20].filter((value) => value <= maxN)) {
  const input = buildCase(n);
  for (let index = 0; index < warmups; index += 1) computeFlis(input.interventions, input.coalitionLosses);
  const samples = [];
  for (let index = 0; index < iterations; index += 1) {
    const start = performance.now();
    computeFlis(input.interventions, input.coalitionLosses);
    samples.push((performance.now() - start) * 1000);
  }
  const sorted = [...samples].sort((left, right) => left - right);
  cases.push({
    interventions: n,
    coalitions: 2 ** n,
    median_us: sorted[Math.floor(sorted.length / 2)],
    p95_us: percentile95(samples),
    iterations,
  });
}

const report = {
  benchmark: "rid-finite-set-flis-v2",
  language: "typescript",
  runtime: process.version,
  implementation: "@rid-ai/core source checkout",
  os: os.platform() + " " + os.release(),
  machine: os.arch(),
  warmups,
  cases,
  timed_region: "computeFlis on prebuilt complete coalition-loss array",
};
const rendered = JSON.stringify(report, null, 2);
const outputArg = process.argv.indexOf("--output");
if (outputArg >= 0) {
  const output = process.argv[outputArg + 1];
  mkdirSync(dirname(output), { recursive: true });
  writeFileSync(output, rendered + "\n", "utf8");
} else {
  process.stdout.write(rendered + "\n");
}
