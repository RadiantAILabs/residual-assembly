"""Serve the 15×17 Snake arcade from RA source or a compiled tick plan."""
import argparse
from pathlib import Path
from http.server import HTTPServer

import torch
from web_handler import Handler
from residual_assembly.backends.qwen35.arcade import ArcadeGame, initial_board, load_logic
from residual_assembly.compiler import build_plan, compile_program, load_plan


DEFAULT_PROGRAM = Path(__file__).with_name("snake.ra")


def load_tick(path=DEFAULT_PROGRAM):
    config = load_plan(path) if path.suffix == ".tqc" else compile_program(path)
    if "grid_tick_source" not in config:
        raise ValueError("Snake requires a qwen.grid on tick program")
    return build_plan(config)["instructions"]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--program', type=Path, default=DEFAULT_PROGRAM, help='Arcade .ra source or compiled .tqc plan')
    parser.add_argument('--model', type=Path, help='Use frozen gates from a local Qwen3.5-4B-Base checkpoint')
    parser.add_argument('--port', default=8768, type=int)
    args = parser.parse_args()
    if args.model is None:
        torch.set_num_threads(2)
    with HTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.active = None
        instructions = load_tick(args.program)
        model = load_logic(args.model)
        server.board = initial_board
        server.new_game = lambda board: ArcadeGame(model, board, instructions)
        print(f'Open http://127.0.0.1:{server.server_port}/', flush=True)
        server.serve_forever()
