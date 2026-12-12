# orderless-math

**Let the language model translate and let exact code do the arithmetic.**

Small language models often understand a word problem but then slip on the arithmetic,
and in chain-of-thought one slip carries through every later step. orderless-math splits the job:

1. A local LLM (Ollama) translates the problem into **declarative equations**. It is told
   *not* to calculate.
2. A small **order-insensitive solver** computes the answer exactly:
   - statements may come in any order, and the unknown may sit on either side of `=`;
   - it propagates single unknowns (linear in x, or in 1/x for rates such as `60 / t = 15`);
   - when stuck, it collects the equations that are linear in the remaining unknowns and
     solves them by **Gaussian elimination over fractions** (ticket and wheel-count style systems);
   - as a last resort, it finds a numeric root for one nonlinear unknown;
   - it detects contradictions and underdetermined programs;
   - it uses `fractions.Fraction` throughout, so `0.1 + 0.2` is exactly `3/10`;
   - it parses with a whitelisted AST and never calls `eval()`, so LLM output cannot run code.
3. If the LLM's program fails, the solver's error message is fed back for **one repair attempt**.

```python
>>> from orderless import solve
>>> r = solve("""2 * (length + width) = 54
... length = 2 * width + 3
... ? length * width""")
>>> print("\n".join(r.trace)); r.answer
length = 19   from  linear system of 3 equations
width = 8   from  linear system of 3 equations
answer_ = 152   from  answer = length * width
Fraction(152, 1)
```

## Evaluation

`data/problems.jsonl` holds 24 original multi-step word problems (money, rates, mixtures,
ages, systems), written for this project with hand-computed answers and gold equations.

```bash
python3 eval.py gold                          # solver only
python3 eval.py llm --model llama3.1:8b       # symbolic pipeline vs direct chain-of-thought
python3 -m unittest discover -s tests
```

**Solver, order-invariance check:** 480/480. Every gold program, shuffled into 20 random
statement orders, gives the exact gold answer.

**LLM pipelines (temperature 0, local, 24 problems):**

| Model | LLM → equations → solver | Direct chain-of-thought | Symbolic: answered / right when it answered | Both agree → correct | Mean time (symbolic / direct) |
|---|---|---|---|---|---|
| llama3.1:8b | 14/24 | **23/24** | 17 / 14 (82%) | **14/14** | 1.3 s / 4.8 s |
| qwen2.5-coder:14b | 20/24 | **24/24** | 21 / 20 (95%) | **20/20** | 2.7 s / 14.7 s |

What this shows. Chain-of-thought won, and I'm reporting that as measured.
- **The paper's headline did not reproduce here.** It reported Prolog generation beating CoT on GSM8K. In this setup (prompting only, no fine-tuning, easier problems, 2026 local models) direct CoT was more accurate. A fair reading is that the paper's gains came with *fine-tuning* on its GSM8K-Prolog data, which this project does not do.
- **Symbolic failures are mostly loud and CoT failures are silent.** 7 of llama's 10 symbolic failures were programs the solver *rejected* (a `?` placed mid-line, units written into names like `1_usd`, contradictions it detected) rather than wrong numbers. The CoT error was a confident wrong answer.
- **Agreement works as a free verifier.** Whenever the two pipelines produced the same number, it was correct: 14/14 and 20/20. Accepting answers only on agreement gives 58% (llama) or 83% (qwen) coverage at 100% precision on this set, with no labels needed.
- The symbolic pipeline is **3.7–5.4× faster** because it writes far fewer tokens.
- The one-shot repair loop fixed **0** of the failures. Telling the model the solver's error wasn't enough, and it repeated the same mistake.
- Next steps: constrained output (a JSON or grammar mode) to remove format failures, ratio-problem examples in the prompt, and a small fine-tune like the paper's.

## Credit

The core idea, having the LLM write a symbolic program and letting an interpreter do the arithmetic,
comes from **Xiaocheng Yang, Bingsen Chen and Yik-Cheung Tam, "Arithmetic Reasoning with LLM: Prolog
Generation & Permutation", NAACL 2024** ([paper](https://aclanthology.org/2024.naacl-short.61),
[arXiv:2405.17893](https://arxiv.org/abs/2405.17893)). The paper uses Prolog and permutes
predicates as *training-data augmentation*. This project is an independent, prompting-only take
on the same idea. It uses a purpose-built equation language and solver instead of Prolog, uses
permutation as a *correctness test* of the solver, and adds the linear-system stage and
error-feedback repair. No code or data from the paper was used. The problems are original, not GSM8K.

### People and resources

- **Xiaocheng Yang, Bingsen Chen and Prof. Yik-Cheung (Wilson) Tam** (NYU): the paper above, the seed of this project.
- **Models and runtime:** local models served with [Ollama](https://ollama.com): Meta's Llama 3.1 8B ("Built with Llama", used under the Llama 3.1 Community License), and Alibaba's Qwen2.5-Coder 14B (Qwen team, Apache 2.0).
- **Development:** built with [Claude Code](https://claude.com/claude-code) (Anthropic) as an AI pair programmer.

## License

MIT. See [LICENSE](LICENSE).
