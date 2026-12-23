"""Apply original and unlearned recurrent blocks in a specified sequence on TOFU."""

import torch

from .analysis import write_csv
from .evaluation import answer_logprobs, autocast_for, batches, prepare, score_rows, tofu_parser
from .models import load_model, ouro_substitute, readout_states
from .models.dory import dory_substitute


@torch.inference_mode()
def main():
    p = tofu_parser(__doc__)
    p.add_argument("--updated", required=True, help="Model after unlearning")
    p.add_argument(
        "--patterns", nargs="+", default=["OOOO", "OOOU", "OOUU", "OUUU", "UUUO", "UUUU"]
    )
    p.add_argument(
        "--pretrained",
        help="Ouro only. Replace the state entering loop 2 with the pretrained state",
    )
    p.set_defaults(batch_size=1)
    args = p.parse_args()
    if args.family not in ("ouro", "dory") or (args.pretrained and args.family != "ouro"):
        p.error("Use Ouro or Dory for substitution and Ouro for a state transplant")
    if len(set(args.patterns)) != len(args.patterns) or any(
        len(s) != 4 or set(s) - set("OU") for s in args.patterns
    ):
        p.error("Use unique four-letter patterns, e.g. OOOO OOOU UUUU")
    original, tok = prepare(args)
    options = {"dtype": getattr(torch, args.dtype), "trust_remote_code": args.trust_remote_code}
    updated = load_model(args.updated, args.family, **options).to(args.device).eval()
    donor = (
        load_model(args.pretrained, "ouro", **options).to(args.device).eval()
        if args.pretrained
        else None
    )
    rows = {pattern: [] for pattern in args.patterns}
    for i, keys, batch in batches(args, tok):
        ids, mask, labels = (batch[k] for k in ("input_ids", "attention_mask", "labels"))
        patches = readout_states(donor, "ouro", ids, mask, [1]) if donor is not None else None
        for pattern in args.patterns:
            if args.family == "ouro":
                logits = ouro_substitute(original, updated, ids, mask, pattern, patches=patches)
            else:
                with autocast_for(args):
                    logits = dory_substitute(original, updated, ids, mask, pattern)
            values = {j: answer_logprobs(x, labels).tolist() for j, x in logits.items()}
            rows[pattern].extend(score_rows(i, keys, values))
            del logits
    for pattern, scores in rows.items():
        suffix = "_pretrained_h1" if donor is not None else ""
        write_csv(args.output / f"{pattern}{suffix}.csv", scores)


if __name__ == "__main__":
    main()
