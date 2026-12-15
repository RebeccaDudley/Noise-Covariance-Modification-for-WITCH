import yaml


def make_covariance_yaml(template_yaml, output_yaml):
    """Generate a config with fixed sky centers and a shared tile width."""
    with open(template_yaml, "r") as source:
        config = yaml.safe_load(source)

    regions = config["covariance_regions"]
    cluster = regions["cluster"]
    # Preserve the explicit RA and Dec of each tile when the FITS cutout changes.
    regions["background"] = [
        dict(region, width=cluster["width"]) for region in regions["background"]
    ]

    with open(output_yaml, "w") as output:
        yaml.safe_dump(config, output, sort_keys=False)

    print(f"Created: {output_yaml}")


if __name__ == "__main__":
    make_covariance_yaml(
        "covariance_A3016-3017.yaml",
        "covariance_A3016-3017_generated.yaml",
    )
