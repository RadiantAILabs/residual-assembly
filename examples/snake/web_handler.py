"""HTTP transport for a single loopback player."""
import json
import secrets
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

HERE = Path(__file__).resolve().parent

class Handler(BaseHTTPRequestHandler):
    def reply(self, code, value, mime='application/json'):
        data = json.dumps(value).encode() if mime=='application/json' else value
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path=='/':
            self.reply(200,(HERE/'index.html').read_bytes(),'text/html; charset=utf-8')
        else:
            self.reply(404,{'error':'Unknown path'})

    def do_POST(self):
        if self.headers.get_content_type()!='application/json':
            return self.reply(415,{'error':'Expected JSON'})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=1024:
                raise ValueError('Invalid request length')
            data=json.loads(self.rfile.read(length))
            if not isinstance(data,dict):
                raise ValueError('Expected an object')
            if self.path=='/new':
                board=self.server.board(data['layout'])
                game_id=secrets.token_hex(16)
                game = self.server.new_game(board)
                self.server.active = (game_id, game)
                return self.reply(200, dict(id=game_id, board=board))
            if self.path=='/turn':
                active=self.server.active
                if not active or data.get('id')!=active[0]:
                    return self.reply(409,{'error':'Session expired. Start a new game.'})
                start=time.monotonic()
                result=active[1].turn(data['key'])
                result['seconds']=round(time.monotonic()-start,3)
                return self.reply(200,result)
            self.reply(404,{'error':'Unknown path'})
        except (ValueError,KeyError,TypeError) as exc:
            self.reply(400,{'error':str(exc)})
