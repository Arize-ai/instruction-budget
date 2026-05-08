"""Generate sampling matrices for both universes.

Run after expanding the vocabulary. Idempotent — same seed, same output.
"""

from __future__ import annotations

from src.sampling import (
    EXTENDED,
    PAPER,
    UNIVERSES,
    generate_sampling_matrix,
    save_sampling_matrix,
)


def main() -> None:
    for universe in UNIVERSES.values():
        if not universe.vocab_path.exists():
            print(f"skipping {universe.name}: {universe.vocab_path} not found")
            continue
        samples = generate_sampling_matrix(universe)
        save_sampling_matrix(samples, universe)
        ds = sorted(samples)
        print(
            f"wrote {universe.samples_path}: "
            f"{universe.name} vocab, densities {ds[0]}..{ds[-1]} ({len(ds)} points), "
            f"{len(samples[ds[0]])} seeds each"
        )


if __name__ == "__main__":
    main()
