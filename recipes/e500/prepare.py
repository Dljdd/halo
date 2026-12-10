"""Prepare local E500 inputs; never downloads, trains, publishes or launches jobs."""
import argparse
import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'source'))
training_bundle = importlib.import_module("competition.ledgerpe_assisted.training_bundle")
verify_sources = importlib.import_module("generate_data").verify_sources


def pin(path, expected):
    if not path.is_file() or path.is_symlink() or path.resolve() != path.absolute():
        raise ValueError('Canonical regular local input required: ' + str(path))
    if path.stat().st_size != expected['bytes']:
        raise ValueError('Input size differs: ' + path.name)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected['sha256']:
        raise ValueError('Input SHA256 differs: ' + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export-arrow', help='Exact original frontend Arrow export; CPU data preparation only')
    export.add_argument('--original-source', type=Path, required=True)
    export.add_argument('--base-assets', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    recipe = commands.add_parser('recipe', help='Write all44 original settings with exactly three local path substitutions')
    recipe.add_argument('--bundle', type=Path, required=True)
    recipe.add_argument('--checkpoints', type=Path, required=True)
    recipe.add_argument('--output', type=Path, required=True)
    adapter = commands.add_parser('attach-adapter', help='Copy only the exact original E500 adapter/config from local files')
    adapter.add_argument('--input', type=Path, required=True)
    adapter.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify_sources()
    lineage = json.loads((ROOT / 'lineage/e500-parent-lineage.json').read_text())
    if args.command == 'export-arrow':
        names = dict(training_bundle.TOKENIZER_SHA256)
        receipt = training_bundle.export_training_bundle(args.original_source.absolute(), lineage['protocol_training']['original_source_sha256'], args.output.absolute(), {name: (args.base_assets / name).absolute() for name in names}, ROOT / 'effective-recipe.json')
        (args.output / 'fresh-export-receipt.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        sys.stdout.write('Fresh local Arrow export verified; no native proof or training was executed.' + "\n")
    elif args.command == 'recipe':
        if args.output.exists():
            raise ValueError('Output config already exists')
        original = training_bundle.verify_recipe((ROOT / 'effective-recipe.json').read_bytes())
        bundle = args.bundle.absolute()
        config = {**original, 'dataset': [str(bundle / 'aligned-dataset')], 'chat_template': str(bundle / 'gemma-aligned.jinja'), 'output_dir': str(args.checkpoints.absolute())}
        args.output.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')
        sys.stdout.write('Wrote44-field original recipe with three declared path relocations; no training executed.' + "\n")
    else:
        expected = {'adapter_model.safetensors': lineage['checkpoint_adapter'], 'adapter_config.json': lineage['checkpoint_config']}
        source, output = args.input.absolute(), args.output.absolute()
        if output.exists() or output.is_symlink() or output.resolve() != output:
            raise ValueError('Fresh canonical adapter output required')
        for name, value in expected.items():
            pin(source / name, value)
        output.mkdir()
        for name, value in expected.items():
            shutil.copyfile(source / name, output / name)
            pin(output / name, value)
        sys.stdout.write('Attached exact original E500 adapter/config; no model was loaded.' + "\n")


if __name__ == '__main__':
    main()
