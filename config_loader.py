"""Configuration loading utilities with YAML parsing and CLI overrides."""

import os
import yaml
import argparse

#  Config Loader with ArgParse for CLI Overrides

def config_loader():
    """
    Load the project configuration and apply command-line overrides.

    The loader reads the selected YAML file, exposes each scalar config value as an
    optional CLI flag, and resolves project-local paths that begin with `"./"` against
    the project root inferred from the config file location.

    Returns:
        dict: Nested configuration dictionary with any CLI overrides applied.
    """

    default_config_path = os.path.join(
        os.path.dirname(__file__),
        "configs",
        "config.yaml"
    )

    parser = argparse.ArgumentParser(description="Config Parser")

    parser.add_argument("--config", type=str, default=default_config_path, help="Path to config file")
    args, _ = parser.parse_known_args()

    with open(args.config, "r") as f:
        config_file = yaml.safe_load(f)

    project_root = os.path.dirname(os.path.dirname(args.config))

    for section, params in config_file.items():
        if isinstance(params, dict):
            for key, value in params.items():
                if isinstance(value, str) and value.startswith("./"):
                    config_file[section][key] = os.path.normpath(os.path.join(project_root, value[2:]))
                parser.add_argument(f"--{key}", type=type(value), help=f"{key} parameter")
            
    args = parser.parse_args()


    for section, params in config_file.items():
        if isinstance(params, dict):
            for key in params.keys():
                value = getattr(args, key)
                if value is not None:
                    config_file[section][key] = value

    return config_file


#  Test Case for the YAML Parser

if __name__ == "__main__":
    test_parse = config_loader()
    print(type(test_parse), "\n", test_parse)
