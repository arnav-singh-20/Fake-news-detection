// In-browser inference for the fake-news detector: INT8 ONNX model + word-occlusion explanations.
// Runs fully on the client with transformers.js (ONNX Runtime Web). Mirrors src/predictor.py.
import { env, AutoTokenizer, AutoModelForSequenceClassification } from "@huggingface/transformers";

const MODEL_ID = "models/onnx";
const MAX_LEN = 256;
const STOP = new Set(`a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those he she they we you i his her their our your them him us me my not no so than then
there here also has have had do does did will would can could should may might just about into over after
before up out who whom which what when where why how all any each more most other some such only own same
very s t don`.split(/\s+/));
const WORD_RE = /[A-Za-z][A-Za-z'\-]+/g;

const LEAKAGE = [
  [/^\s*[A-Z][A-Za-z.,/ \-]{0,80}\(Reuters\)\s*[-–—]\s*/, ""],
  [/\(Reuters\)|\bReuters\b/gi, " "],
  [/(?:\b(?:Google|Pinterest|Digg|Linkedin|Reddit|Stumbleupon|Print|Delicious|Pocket|Tumblr|Facebook|Twitter|Email|WhatsApp)\b\s*){3,}/gi, " "],
  [/Featured image (?:via|credit)[^\n]*/gi, " "],
  [/(?:Photo|Image) (?:credit|via|by)\s*:?[^\n]{0,80}/gi, " "],
  [/21st Century Wire[^\n]*/gi, " "],
  [/\(Reprinted from[^)]*\)/gi, " "],
  [/Send (?:him|her|them) an email at[^\n]*/gi, " "],
  [/\[email(?:&#160;|\s)protected\]/gi, " "],
  [/\bgetty images\b/gi, " "],
  [/[—–-]\s*[^\n()]{0,60}\(@\w+\)\s*\w+ \d{1,2}, \d{4}/g, " "],
  [/pic\.twitter\.com\/\S+/gi, " "],
  [/https?:\/\/\S+|www\.\S+/gi, " "],
  [/@\w+/g, " "],
];

export function removeLeakage(text) {
  let t = String(text).normalize("NFKC");
  for (const [re, rep] of LEAKAGE) t = t.replace(re, rep);
  t = t.normalize("NFKC").replace(/[’‘]/g, "'").replace(/[“”]/g, '"');
  return t.replace(/\s+/g, " ").trim();
}

let tokenizer = null, model = null;

export async function init({ localModelPath, onProgress } = {}) {
  env.allowLocalModels = true;
  env.allowRemoteModels = false;
  if (localModelPath) env.localModelPath = localModelPath;
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
  model = await AutoModelForSequenceClassification.from_pretrained(MODEL_ID, {
    dtype: "fp32", model_file_name: "model.int8", subfolder: "", progress_callback: onProgress,
  });
}

export async function proba(texts, batchSize = 8) {
  const out = new Array(texts.length);
  const order = texts.map((t, i) => i).sort((a, b) => texts[a].length - texts[b].length); // less padding
  for (let i = 0; i < order.length; i += batchSize) {
    const idx = order.slice(i, i + batchSize);
    const enc = tokenizer(idx.map(j => texts[j]), { padding: true, truncation: true, max_length: MAX_LEN });
    const { logits } = await model(enc);
    const d = logits.data;
    idx.forEach((j, k) => {
      const a = d[k * 2], b = d[k * 2 + 1], m = Math.max(a, b);
      const ea = Math.exp(a - m), eb = Math.exp(b - m);
      out[j] = eb / (ea + eb);
    });
    await new Promise(r => setTimeout(r)); // let the UI repaint between batches
  }
  return out;
}

const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export async function predict(rawText, { explain = true, topK = 12, maxWords = 25, onProgress } = {}) {
  const text = removeLeakage(rawText);
  const p = (await proba([text]))[0];
  const nWords = text.split(/\s+/).filter(Boolean).length;
  const out = { label: p >= 0.5 ? "FAKE" : "REAL", p_fake: p, n_words: nWords, warnings: [] };
  if (nWords < 40) out.warnings.push("Very short text: the model was trained on full news articles, so predictions on headlines or single claims are unreliable.");
  if (p >= 0.4 && p <= 0.6) out.warnings.push("Low confidence: the model is close to 50/50 on this text.");
  if (explain) {
    const counts = new Map();
    for (const w of text.match(WORD_RE) || []) {
      const lw = w.toLowerCase();
      if (!STOP.has(lw) && lw.length > 2) counts.set(lw, (counts.get(lw) || 0) + 1);
    }
    const words = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a)).slice(0, maxWords);
    const variants = words.map(w => text.replace(new RegExp(`\\b${escRe(w)}\\b`, "gi"), " "));
    const probs = [];
    for (let i = 0; i < variants.length; i += 8) {
      probs.push(...await proba(variants.slice(i, i + 8)));
      onProgress && onProgress(Math.min(i + 8, variants.length), variants.length);
    }
    const imp = words.map((w, i) => ({ word: w, impact: p - probs[i] }));
    out.explanation = imp.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact)).slice(0, topK)
      .filter(e => Math.abs(e.impact) > 1e-4)
      .map(e => ({ word: e.word, impact: e.impact, direction: e.impact > 0 ? "fake" : "real" }));
  }
  return out;
}
