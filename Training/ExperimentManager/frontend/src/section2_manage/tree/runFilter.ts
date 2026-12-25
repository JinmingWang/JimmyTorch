import type { Message } from "../../language";
import type { RunKey } from "../../state/runTree";

type Predicate = (run: RunKey) => boolean;
type RunFilter = { matches: Predicate; error: Message | null };

const operators = new Map([
  ["&", "and"], ["&&", "and"], ["|", "or"], ["||", "or"], ["!", "not"],
]);

class FilterError extends Error {
  constructor(readonly label: Message) { super(label); }
}

function tokenize(query: string) {
  const tokens: string[] = [];
  // Keep phrases intact, including literal operators. Leave unfinished quotes
  // as a separate token so the input can suggest how to complete the phrase.
  const parts = query.toLowerCase().match(/"(?:\\.|[^"\\])*"|“[^”]*”|["“”]|[^"“”]+/g);
  for (const part of parts ?? []) {
    if (/^["“”]/.test(part)) {
      tokens.push(part.length === 1 ? '"' : '"' + part.slice(1, -1) + '"');
      continue;
    }
    // Accept full-width punctuation from Chinese keyboards outside quotes.
    const plain = part.replace(/[＆｜！（）：]/g, mark => mark.normalize("NFKC"));
    const words = plain.match(/[()!]|&&?|\|\|?|(?:dataset|model|run):|[^\s()!&|]+/g);
    for (const word of words ?? []) tokens.push(operators.get(word) ?? word);
  }
  return tokens;
}

// Compile once per edit. Each predicate sees the three names of a single run,
// so AND can combine different levels without combining different runs.
export function compileRunFilter(query: string): RunFilter {
  const tokens = tokenize(query);
  if (!tokens.length) return { matches: () => true, error: null };
  let index = 0;

  function take(token: string) {
    if (tokens[index] !== token) return false;
    index++;
    return true;
  }

  function parseOr(depth: number, field?: keyof RunKey): Predicate {
    const choices = [parseAnd(depth, field)];
    while (take("or")) choices.push(parseAnd(depth, field));
    return choices.length === 1 ? choices[0] : run => choices.some(test => test(run));
  }

  function parseAnd(depth: number, field?: keyof RunKey): Predicate {
    const terms = [parseTerm(depth, field)];
    while (index < tokens.length && tokens[index] !== "or" && tokens[index] !== ")") {
      take("and"); // Adjacent terms also mean AND.
      terms.push(parseTerm(depth, field));
    }
    return terms.length === 1 ? terms[0] : run => terms.every(test => test(run));
  }

  function parseTerm(depth: number, field?: keyof RunKey): Predicate {
    let negate = false;
    while (take("not")) negate = !negate;
    if (take("dataset:")) field = "dataset";
    else if (take("model:")) field = "model";
    else if (take("run:")) field = "run_name";

    let test: Predicate;
    if (take("(")) {
      if (depth >= 64) throw new FilterError("Too many nested groups.");
      test = parseOr(depth + 1, field);
      if (!take(")")) throw new FilterError("Add a closing parenthesis.");
    } else {
      const word = tokens[index++];
      if (!word || word === "and" || word === "or" || word === "not" || word === ")" || word === '""') {
        throw new FilterError("Enter a search term.");
      }
      if (word === '"') throw new FilterError("Add a closing quote.");
      const text = word.startsWith('"') ? word.slice(1, -1).replace(/\\(["\\])/g, "$1") : word;
      test = field
        ? run => run[field].includes(text)
        : run => run.dataset.includes(text) || run.model.includes(text) || run.run_name.includes(text);
    }
    return negate ? run => !test(run) : test;
  }

  try {
    const test = parseOr(0);
    if (index !== tokens.length) throw new FilterError("Remove the extra closing parenthesis.");
    return {
      matches: run => test({
        dataset: run.dataset.toLowerCase(),
        model: run.model.toLowerCase(),
        run_name: run.run_name.toLowerCase(),
      }),
      error: null,
    };
  } catch (error) {
    if (!(error instanceof FilterError)) throw error;
    return { matches: () => false, error: error.label };
  }
}
