import os
from pathlib import Path
import paramiko

HOST = '192.168.123.99'
def connect():
    client = paramiko.SSHClient()
    client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
    password = os.environ.get('TIDESENSE_PASSWORD')
    password_file = Path(__file__).resolve().parents[4] / '.local' / 'camera-password'
    if password is None and password_file.is_file():
        password = password_file.read_text().rstrip('\r\n')
    client.connect(HOST, username='root', password=password,
                   timeout=10, look_for_keys=True, allow_agent=True)
    return client

def execute(client, command, timeout=60):
    i,o,e = client.exec_command(command,timeout=timeout)
    result=o.read().decode(errors='replace'); error=e.read().decode(errors='replace')
    status=o.channel.recv_exit_status()
    i.close();o.close();e.close()
    if status: raise RuntimeError(f'{command}: {status}\n{error}\n{result}')
    return result+error

if __name__=='__main__':
    import sys
    c=connect()
    try: print(execute(c,sys.argv[1],timeout=120))
    finally:c.close()
