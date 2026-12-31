"""Main entry point of the Call Me Maybe project."""

import sys
import time

from pydantic import ValidationError

from src.cli import parse_arguments
from src.constrained_decoder import NoCallError
from src.function_caller import FunctionCaller
from src.llm_handler import LLMHandler
from src.output import save_results
from src.parser import load_input_files
from src.validator import (
    FunctionCallResult,
    validate_function_definitions,
    validate_prompts,
)
from src.vocabulary import load_vocabulary


def main() -> int:
    """Run the function calling application.

    Returns:
        The process exit code (0 on success).
    """
    args = parse_arguments()

    try:
        functions_data, prompts_data = load_input_files(
            args.functions_definition,
            args.input,
        )
        definitions = validate_function_definitions(functions_data)
        prompts = validate_prompts(prompts_data)
    except (OSError, ValueError, ValidationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    try:
        llm = LLMHandler()
        vocab = load_vocabulary(llm.vocab_path())
    except Exception as error:
        print(
            f"Error: cannot load the model: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 1

    caller = FunctionCaller(llm=llm, vocab=vocab, definitions=definitions)

    results = []
    failed = 0
    rejected = 0
    for index, item in enumerate(prompts, start=1):
        # Every prompt keeps its place: no call means an empty name.
        no_call = FunctionCallResult(
            prompt=item.prompt, name="", parameters={}
        )
        if not item.prompt.strip():
            print(f"[{index}/{len(prompts)}] No call: empty prompt")
            results.append(no_call.model_dump())
            rejected += 1
            continue
        started = time.monotonic()
        try:
            call = caller.call(item.prompt)
        except NoCallError as error:
            print(f"[{index}/{len(prompts)}] Rejected: {error}")
            results.append(no_call.model_dump())
            rejected += 1
            continue
        except Exception as error:
            print(
                f"[{index}/{len(prompts)}] Failed: "
                f"{type(error).__name__}: {error}", file=sys.stderr
            )
            results.append(no_call.model_dump())
            failed += 1
            continue
        results.append(call.model_dump())
        elapsed = time.monotonic() - started
        print(
            f"[{index}/{len(prompts)}] {call.name} "
            f"{call.parameters} ({elapsed:.1f}s)"
        )

    try:
        save_results(results, args.output)
    except (OSError, TypeError, ValueError) as error:
        print(f"Error: cannot write output: {error}", file=sys.stderr)
        return 1

    print(f"Saved {len(results)} result(s) to {args.output}")
    if rejected:
        print(f"{rejected} prompt(s) rejected (no call).")
    if failed:
        print(f"{failed} prompt(s) could not be processed.", file=sys.stderr)
    return int(failed > 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        sys.exit(130)
