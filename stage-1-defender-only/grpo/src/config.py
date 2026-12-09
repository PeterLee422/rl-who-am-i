"""
파일럿 기본값에 선택한 YAML 파일의 설정을 반영하고, 명령줄에서 명시한 값을 우선 적용합니다.
"""

import math
import re
from pathlib import Path

import yaml

GRPO = Path(__file__).resolve().parents[1]
PILOT = GRPO / "configs/pilot.yaml"


def read_pilot(path):
    with path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"Expected YAML settings sections in {path}")
    return settings


DEFAULTS = read_pilot(PILOT)


def parse_pilot_args(parser, section, argv=None):
    parser.add_argument("--run-id", help="Name shared by outputs/ and records/ (default: pilot)")
    parser.add_argument("--config", type=Path, help="YAML overrides for configs/pilot.yaml")
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    try:
        if args.run_id is not None and (
            not args.run_id or args.run_id in (".", "..") or Path(args.run_id).name != args.run_id
        ):
            raise ValueError("run-id must be a single directory name.")
        
        settings = {group: entries.copy() for group, entries in DEFAULTS.items()}
        if args.config:
            for group, entries in read_pilot(args.config).items():
                if group not in settings or not isinstance(entries, dict):
                    raise ValueError(f"Unknown settings section: {group}")
                
                for key, value in entries.items():
                    if key not in settings[group]:
                        raise ValueError(f"Unknown setting: {group}.{key}")
                    
                    expected = type(settings[group][key])
                    if expected is float and type(value) is int:
                        value = float(value)

                    if type(value) is not expected:
                        raise ValueError(f"{group}.{key} expects {expected.__name__}")
                    
                    settings[group][key] = value

        for key, value in (settings["game"] | settings[section]).items():
            if getattr(args, key, None) is None:
                setattr(args, key, value)

        if args.max_attempts < 1 or not 1 <= args.max_new_tokens < args.context_length:
            raise ValueError("Require max_attempts >= 1 and 1 <= max_new_tokens < context_length.")
        
        if section == "train":
            if not math.isfinite(args.turn_bonus) or args.turn_bonus < 0:
                raise ValueError("turn_bonus must be finite and non-negative.")
            
            if min(args.steps, args.rank, args.save_steps, args.lora_alpha_multiplier) < 1 or args.group_size < 2:
                raise ValueError("Require positive training settings and group_size >= 2.")
            
            if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
                raise ValueError("learning_rate must be finite and positive.")
            
            if not args.target_modules:
                raise ValueError("target_modules cannot be empty.")
            
            re.compile(args.target_modules)
        elif args.split not in ("validation", "test") or args.repeats < 1:
            raise ValueError("Require validation or test split and repeats >= 1.")
        
    except (OSError, ValueError, re.error, yaml.YAMLError) as error:
        parser.error(str(error))
        
    return args
