*This activity has been created as part of the 42 curriculum by sabu-kha.*

# call me maybe

## Description

This program turns a request written in plain language into a function call.
It does not solve the request. For `What is the sum of 265 and 345?` it
returns which function to call and with which arguments:

```json
{
  "prompt": "What is the sum of 265 and 345?",
  "name": "fn_add_numbers",
  "parameters": { "a": 265.0, "b": 345.0 }
}
```

The model is **Qwen/Qwen3-0.6B**. A small model often writes broken JSON when
asked freely, so every generated value goes through **constrained decoding**:
tokens that would break the expected format are removed before one is chosen.

## Instructions

Requirements: Python 3.10 or newer and
[`uv`](https://docs.astral.sh/uv/). The `llm_sdk` package must be in
`llm_sdk/`. The model is downloaded on the first run.

```bash
make install   # create the environment and install dependencies
make run       # run on the default files
make debug     # run under pdb
make lint      # flake8 and mypy
make clean     # remove caches
```

If your home directory is small, point the model cache somewhere else with
the `HF_HOME` environment variable before running.

Custom files:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

## Algorithm explanation

### Overview

1. Load and validate the function definitions and the prompts.
2. Load the model and its vocabulary file, and turn each byte-level token
   back into the text it stands for.
3. For each prompt, build a context describing the functions and the request.
4. Write the fixed parts of the JSON (braces, keys, commas) in code, and let
   the model generate only the function name and the argument values.

### Token masking

At each step the model gives one score (logit) per token. The active
constraint returns the IDs of the allowed tokens, every other score is set to
`-inf`, and the highest remaining score is chosen.

| Constraint         | Allowed tokens                                     |
|--------------------|----------------------------------------------------|
| `ChoiceConstraint` | Those keeping the text a prefix of a valid option  |
| `StringConstraint` | Valid JSON string content and valid escapes        |
| `LiteralStringConstraint` | One of the texts quoted in the request   |
| `NumberConstraint` | Those keeping the text a valid number or integer   |

`ChoiceConstraint` is used for function names and booleans. Once only one
option is still possible, its remaining characters are added without calling
the model.

Two rules use the request to limit argument values. They never choose the
function:

- If all parameters are numbers and the request has enough numbers written in
  digits, the model must pick among them (`1,000` is read as `1000`, `+5` as
  `5`). If there are not enough, as in "square root of sixteen", any valid
  number is allowed.
- If the only parameter is a string and the request has quoted text, the
  model must copy one of the quoted texts.

### Starting a value

The tokenizer joins ` "` and `[` into one token, ` "[`. If the program wrote
the quote itself, the model would take it as a sign that no `[` comes next,
and it wrote the regex `aeiouAEIOU` without brackets. So the model picks the
token that holds the quote, limited to tokens that start with ` "` and go on
with a valid value. The fixed text between two values is encoded in one piece
for the same reason.

### Characters split between tokens

One emoji can take several tokens, each holding only some of its bytes. These
bytes are kept as placeholders (Python's `surrogateescape`), and only tokens
that can finish the character are allowed until it is complete.

### When no function fits

The model can also choose the reserved name `no_function`. The output then has
`"name": ""` and `"parameters": {}`. An empty prompt, or one that fails with
an unexpected error, gets the same object, so there is always exactly one
object per prompt, in input order.

### Ending a field

Tokenizers often join punctuation, for example `"}` or `}}`. A field
therefore ends on any token that starts the delimiter:

- a string ends at the first unescaped quote inside a token, and the text
  before that quote is kept;
- a number ends on a token beginning with `,`, `}`, `]` or whitespace, only
  if the number is already complete.

Numbers are limited to about 128 characters and strings to a length based on
the request, so generation always stops.

## Design decisions

- **Structure in code, content from the model.** Fewer model calls, and the
  structure cannot be wrong.
- **Nothing forced while the name is ambiguous.** Forcing the shared prefix
  `fn_` would split the name differently from how the model naturally
  tokenizes it, and bias the choice.
- **Chat format prompt.** The prompt follows the Qwen3 chat format with an
  empty thinking block. The prompt guides the choice; validity comes from
  the masks.
- **`no_function` is listed like a real function.** Before, refusing meant
  closing an empty name, and the model answered "How Are You?" with
  `fn_greet`.
- **Short examples in the prompt** show what a regex and a symbol look like.
- **Greedy decoding.** The same input gives the same output.
- **Pydantic** validates the inputs and results and defines the classes.
- **numpy** masks the whole vocabulary quickly.

## Performance analysis

- **Reliability:** names always come from the definitions file and values
  match their declared types, because invalid tokens cannot be selected.
- **Accuracy:** choosing the function and the value is still up to a small
  model, so some answers can be wrong, mostly regular expressions.
- **Speed:** one forward pass per generated token. Fixed template text and
  forced name endings cost no model call. The time for each prompt is
  printed when the program runs.
- **Measured on a 42 school computer:** `tests/run_accuracy.py` gave 55 of 56
  requests (98%) with the right function and arguments, in 538 seconds (9.6
  seconds per request). The one mistake: "Translate 'hello' to French", which
  no function can do, was answered with `fn_get_square_root`. The 11 sample
  prompts were all correct and took under two minutes; the three regex
  prompts are the slowest because they have the most tokens to generate.

## Challenges faced

- **Wrong function chosen.** Many different prompts all returned the square
  root function. The shared prefix of the names was forced before the model
  could choose, and the prompt did not use the chat format. Both were
  changed.
- **Values running too long.** Only an exact `"`, `,` or `}` token could end
  a field, so joined tokens were rejected and generation continued. Fields now
  end on any token that starts the delimiter.
- **Byte-level tokens.** The vocabulary file stores bytes as placeholder
  characters, which must be decoded before checking a token.
- **Linting.** `flake8 .` also scanned the virtual environment and
  `llm_sdk`; `.flake8` now excludes them.

## Testing strategy

- Run the provided prompts with `make run` and compare each function and
  argument with what the request asks.
- Try edge cases: empty prompts, quotes and backslashes, negative and decimal
  numbers, large numbers, missing files and invalid JSON.
- Test the decoder without the real model by replacing it with one that
  returns random scores, and check that the output stays valid.
- Measure accuracy on 56 requests and two sets of functions, one of them with
  integers, booleans and mixed types, with `tests/run_accuracy.py`.
- Run `make lint` after every change.

## Example usage

```bash
$ make run
[1/11] No call: empty prompt
[2/11] ...
[3/11] fn_greet {'name': 'shrek'} (<time>s)
...
Saved 11 result(s) to data/output/function_calls.json
```

This shows the format of the output; values depend on the model.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)
- [JSON syntax](https://www.json.org/)
- [uv documentation](https://docs.astral.sh/uv/)

### AI usage

An AI assistant (Claude) was used to find why the wrong functions were being
chosen, to change the name selection, field endings, prompt and lint setup,
to test the decoder with a stand-in model, and to write this README. It was
also used for the one-object-per-prompt output, number reading, split
characters, the `no_function` choice and the tests. ChatGPT helped with
earlier robustness changes.
