// Vector Clouds: the coupon test (Node version, no dependencies).
//
// Same test as coupons.py. Turns each coupon into a "cloud" of word vectors,
// finds the cloud's center, and measures whether it leans toward a community
// cloud or a transaction cloud. Uses Stanford's GloVe vectors
// (glove-wiki-gigaword-100).
//
// Run (Node 18 or newer):
//     node coupons.mjs
//
// First run downloads about 128 MB to ~/.cache/vector-clouds (outside any synced
// folder). After that it runs offline. If a download is interrupted, just run it again.

import fs from "node:fs";
import zlib from "node:zlib";
import readline from "node:readline";
import path from "node:path";
import os from "node:os";
import { pipeline } from "node:stream/promises";
import { Readable, Transform } from "node:stream";

const CACHE = path.join(os.homedir(), ".cache", "vector-clouds");
const FILE = path.join(CACHE, "glove-wiki-gigaword-100.gz");
const EXPECTED_BYTES = 134300434; // size of the complete file
const URL =
  "https://github.com/RaRe-Technologies/gensim-data/releases/download/" +
  "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz";

// Prints a one-line progress bar that redraws in place.
let lastDraw = 0;
function progress(label, done, total, unit = "") {
  const now = Date.now();
  if (done < total && now - lastDraw < 100) return; // redraw at most 10x a second
  lastDraw = now;
  const pct = Math.min(100, (100 * done) / total);
  const filled = Math.round(pct / 2.5);
  const bar = "#".repeat(filled) + "-".repeat(40 - filled);
  const fmt = (n) => (unit === "MB" ? (n / 1e6).toFixed(1) : n.toLocaleString());
  process.stdout.write(`\r  ${label} [${bar}] ${pct.toFixed(1).padStart(5)}%  ${fmt(done)}/${fmt(total)} ${unit}  `);
  if (done >= total) process.stdout.write("\n");
}

// ---------- load GloVe ----------
// Download to a temporary ".part" file and only rename it when it's complete,
// so an interrupted download never leaves a broken file behind.
async function download() {
  fs.mkdirSync(CACHE, { recursive: true });
  const part = FILE + ".part";
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      console.log(`Downloading GloVe vectors (~128 MB, first run only), attempt ${attempt}...`);
      const res = await fetch(URL);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const total = Number(res.headers.get("content-length")) || EXPECTED_BYTES;
      let got = 0;
      const meter = new Transform({
        transform(chunk, _enc, cb) {
          got += chunk.length;
          progress("Downloading", got, total, "MB");
          cb(null, chunk);
        },
      });
      await pipeline(Readable.fromWeb(res.body), meter, fs.createWriteStream(part));
      if (fs.statSync(part).size !== EXPECTED_BYTES) throw new Error("incomplete download");
      fs.renameSync(part, FILE);
      return;
    } catch (err) {
      console.log(`  Download failed (${err.code || err.message}).`);
      fs.rmSync(part, { force: true });
    }
  }
  throw new Error(
    "Download failed 3 times. Check your connection and run again, or download it by hand:\n" +
    `  curl -L -C - -o "${FILE}" "${URL}"`
  );
}

if (!fs.existsSync(FILE) || fs.statSync(FILE).size !== EXPECTED_BYTES) {
  fs.rmSync(FILE, { force: true });
  await download();
}

console.log("Loading GloVe vectors...");
const lines = readline.createInterface({
  input: fs.createReadStream(FILE).pipe(zlib.createGunzip()),
});
let count = 0, dim = 0, vectors, words = [];
const index = new Map(); // word -> rank (0 = most common)
for await (const line of lines) {
  if (!dim) { // header line: "400000 100"
    [count, dim] = line.split(" ").map(Number);
    vectors = new Float32Array(count * dim);
    continue;
  }
  const parts = line.split(" ");
  const i = words.length;
  if (i % 4000 === 0 || i === count - 1) progress("Loading    ", i + 1, count, "words");
  words.push(parts[0]);
  index.set(parts[0], i);
  for (let d = 0; d < dim; d++) vectors[i * dim + d] = parseFloat(parts[d + 1]);
}

// ---------- vector helpers ----------
const vec = (w) => vectors.subarray(index.get(w) * dim, (index.get(w) + 1) * dim);
const norm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
const unit = (v) => { const n = norm(v); return Float64Array.from(v, (x) => x / n); };
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

// Filler words we drop before building a cloud.
const STOP = new Set(
  "a an the and or of to for in on your you get gets their its is it any our with at by".split(" ")
);
const wordsIn = (text) =>
  (text.toLowerCase().match(/[a-z]+/g) || []).filter((w) => !STOP.has(w) && index.has(w));

// Center of the word cloud.
// weighted=false: plain average, every word counts the same.
// weighted=true:  crude stand-in for attention. Rarer words count more.
//                 GloVe lists words from most to least common, so a word's
//                 position in the list is its rarity rank.
function cloudCenter(text, weighted = false) {
  const ws = wordsIn(text);
  let w = ws.map((x) => (weighted ? Math.log(index.get(x) + 2) : 1));
  const total = w.reduce((s, x) => s + x, 0);
  w = w.map((x) => x / total); // positive, sums to 1: a convex combination
  const center = new Float64Array(dim);
  ws.forEach((x, k) => {
    const u = unit(vec(x));
    for (let d = 0; d < dim; d++) center[d] += w[k] * u[d];
  });
  return unit(center);
}

// ---------- 1. Sanity check: king - man + woman ----------
// Same method as gensim's most_similar: average the unit vectors
// (+king, +woman, -man), then rank every word by cosine.
const q = new Float64Array(dim);
[["king", 1], ["woman", 1], ["man", -1]].forEach(([w, s]) => {
  const u = unit(vec(w));
  for (let d = 0; d < dim; d++) q[d] += (s * u[d]) / 3;
});
const qu = unit(q);
const scores = [];
for (let i = 0; i < count; i++) {
  if (["king", "woman", "man"].includes(words[i])) continue;
  const v = vectors.subarray(i * dim, (i + 1) * dim);
  scores.push([words[i], dot(qu, v) / norm(v)]);
}
scores.sort((a, b) => b[1] - a[1]);
console.log("\nking - man + woman:");
scores.slice(0, 3).forEach(([w, s]) => console.log(`  ${w.padEnd(10)} ${s.toFixed(3)}`));

// ---------- 2. Reference clouds and coupons ----------
const COMMUNITY = "community neighbors together belong gratitude volunteer friends honor";
const TRANSACTION = "discount price purchase sale deal cost payment customer";
const COUPONS = {
  "A: plain coupon":
    "Back to school special. Bring in your device and get 10 percent off any repair.",
  "B: nominate a teacher":
    "Nominate a teacher who needs a phone repair. You get 10 percent off and the teacher gets their phone repaired free.",
  "C: phone case sale": "Back to school sale. 10 percent off all phone cases and chargers.",
};

// ---------- 3. Lean = similarity to community minus similarity to transaction ----------
for (const weighted of [false, true]) {
  console.log(`\nCoupon lean, ${weighted ? "weighted (crude attention)" : "plain average"}:`);
  // Reference clouds are fixed targets (plain average). Only coupons get weighted.
  const C = cloudCenter(COMMUNITY);
  const T = cloudCenter(TRANSACTION);
  for (const [name, text] of Object.entries(COUPONS)) {
    const v = cloudCenter(text, weighted);
    const c = dot(v, C), t = dot(v, T), lean = c - t;
    console.log(
      `  ${name.padEnd(24)} community=${c.toFixed(3)} transaction=${t.toFixed(3)} ` +
        `lean=${lean >= 0 ? "+" : ""}${lean.toFixed(3)}`
    );
  }
}

// ---------- 4. Single words ----------
console.log("\nSingle words:");
for (const [a, b] of [["teacher", "community"], ["teacher", "discount"],
                      ["nominate", "honor"], ["repair", "discount"]]) {
  console.log(`  ${a.padEnd(9)} vs ${b.padEnd(10)} ${dot(unit(vec(a)), unit(vec(b))).toFixed(3)}`);
}
