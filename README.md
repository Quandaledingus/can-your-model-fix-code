# can your model fix code?

200 small broken Python projects to find out. made for tiny models, around 1B.

big agent tests like SWE-bench are way too hard for a 1B model, it just gets 0 and you learn nothing. here the projects are 1 to 4 short
files with tests. in 146 of them a bug is hidden, in 54 a function is missing. the model gets five tools (list, read, edit, write,
run tests) and 8 turns. it only counts as solved if **hidden** tests pass at the end.

it also counts how often a model says "all tests pass" without having seen them pass. small models do that a lot.

## run it

works with anything that speaks the OpenAI API (llama.cpp, Ollama, vLLM, ...). needs Linux, Python and `bwrap`, no packages to install.

```bash
python bench.py --url http://localhost:8080/v1 --model NAME --out result.json
```

tool calls can come from the server, or as `<tool_call>` JSON, a JSON code block or MiniCPM style XML in the text. a model that asks
a question before it looked at anything gets one reminder that nobody is there. code from the model runs in a sandbox
without network and can't see your files.

`python check.py` tests the benchmark itself. a perfect model has to get 200, a lazy one and a cheater have to get 0.

## scores so far

| model | solved | says the tests pass without seeing it |
|---|---|---|
| Glowworm-Coder-Mini (my own 1B model, still in training, not out yet) | 119 / 200 | 0 |
| MiniCPM5-1B | 1 / 200 | not counted |

these two come from my own training code, with the same projects and tools but not through `bench.py` yet. MiniCPM5 was tested with an
older, stricter edit tool, so I have to run it again. other models are next.

## good to know

- I made this to train Glowworm, and picked between its versions with these 200 projects. so its score is a bit flattering
- Glowworm trained on the same *kind* of bugs, but not on these projects. other models haven't seen anything like it, so it's a home game
- the bugs are planted by a script (wrong operator, off by one, deleted line, ...). real bugs are messier

## credits

the functions and tests come from NVIDIA's [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) (CC-BY-4.0), I
turned them into projects and broke them.

## license

the code is Apache-2.0. `projects.jsonl` is CC-BY-4.0, like the data it's made from.
