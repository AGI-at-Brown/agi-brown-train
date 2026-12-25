#!/usr/bin/env bash
'''exec' python3 - "$@" <<'PY'
#'''
import asyncio as aio
import socket
import sys
import webbrowser

# The laptop reads this file via bash. The gateway runs the same file as Python.
# Carry concurrent browser sockets over one SSH connection.
async def relay(reader, output, listener):
    sockets = {}
    def send(key, data=b''):
        output.write(f'{key} {len(data)}\n'.encode() + data)
        if listener is None:
            output.flush()

    async def pump(key, source, dest):
        try:
            while data := await source.read(65536):
                send(key, data)
                if listener is not None:
                    await output.drain()
        except ConnectionError:
            pass
        finally:
            send(key)
            sockets.pop(key, None)
            dest.close()

    if listener is not None:
        import itertools
        ids = itertools.count()
        async def accept(source, dest):
            key = next(ids)
            sockets[key] = dest
            await pump(key, source, dest)
        server = await aio.start_server(accept, sock=listener)
        url = 'http://127.0.0.1:6006/#profile'
        print(url, '(Ctrl-C to stop)', flush=True)
        webbrowser.open(url)

    while line := await reader.readline():
        key, size = map(int, line.split())
        data = await reader.readexactly(size)
        if size and key not in sockets and listener is None:
            source, dest = await aio.open_connection('127.0.0.1', 16006)
            sockets[key] = dest
            aio.create_task(pump(key, source, dest))
        dest = sockets.get(key)
        if dest:
            if data:
                dest.write(data)
            else:
                dest.close()

async def serve():
    reader = aio.StreamReader()
    await aio.get_running_loop().connect_read_pipe(lambda: aio.StreamReaderProtocol(reader), sys.stdin.buffer)
    server = await aio.create_subprocess_exec(
        '.venv/bin/tensorboard', '--logdir', 'artifacts/profiles/qwen',
        '--host', '127.0.0.1', '--port', '16006', stdout=sys.stderr)
    try:
        for _ in range(120):
            if server.returncode is not None:
                raise SystemExit(server.returncode)
            try:
                _, probe = await aio.open_connection('127.0.0.1', 16006)
                probe.close()
                break
            except OSError:
                await aio.sleep(1)
        else:
            raise SystemExit('TensorBoard startup timed out')
        print('READY', flush=True)
        await relay(reader, sys.stdout.buffer, None)
    finally:
        if server.returncode is None:
            server.terminate()
            await server.wait()


async def main():
    listener = socket.create_server(('127.0.0.1', 6006))
    command = 'cd ~/agi-brown-train && exec .venv/bin/python view_qwen.sh --remote'
    proc = await aio.create_subprocess_exec('ssh', '-T', 'szeng26@ssh.cs.brown.edu', command,
                                            stdin=aio.subprocess.PIPE, stdout=aio.subprocess.PIPE)
    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                raise SystemExit('SSH ended before TensorBoard started')
            if line.strip() == b'READY':
                break
            print(line.decode(errors='replace').strip())
        await relay(proc.stdout, proc.stdin, listener)
    finally:
        proc.stdin.close()
        await proc.wait()

try:
    aio.run(serve() if "--remote" in sys.argv else main())
except KeyboardInterrupt:
    pass
sys.exit(0)
PY
