"""Show the registered model comparison."""

from ..v8.verify import verify


def main():
    study = verify()
    print("Policy   Accuracy  Healthy interventions   Retained updates")
    for name, row in study["groups"].items():
        print(f"{name:8} {row['accuracy']:7.3f}% {row['rate']:15.2f}% {row['retained']:17.1f}")
    gain = study["contrasts"]["keep"]
    lo, hi = gain["interval"]
    print(f"Gated PPO vs keep {gain['mean']:+.3f} pp, 95% CI [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
