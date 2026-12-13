// Пакетный nlp.js: на вход в stdin — JSONL {"key", "text"}, на выход в stdout — JSONL
// {"key", "score", "comparative", "vote", "numHits"}. Тот же анализатор, что в
// ../sentiment-compare/analyzers/nlpjs/run.js, но без запуска Node на каждый текст.
const path = require('path');
const readline = require('readline');
const modules = path.join(__dirname, '..', 'sentiment-compare', 'analyzers', 'nlpjs', 'node_modules');
const { Container } = require(path.join(modules, '@nlpjs/core'));
const { SentimentAnalyzer } = require(path.join(modules, '@nlpjs/sentiment'));
const { LangRu } = require(path.join(modules, '@nlpjs/lang-ru'));

(async () => {
  const container = new Container();
  container.use(LangRu);
  const analyzer = new SentimentAnalyzer({ container });
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    if (!line.trim()) continue;
    const { key, text } = JSON.parse(line);
    const r = await analyzer.process({ locale: 'ru', text });
    const s = r.sentiment;
    process.stdout.write(JSON.stringify({
      key, score: s.score, comparative: s.average, vote: s.vote, numHits: s.numHits,
    }) + '\n');
  }
})();
