"""Stream child training output to the terminal and a persistent log."""
import subprocess


def run_logged(command, log_path, label):
    with log_path.open('w', buffering=1) as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        try:
            for line in process.stdout:
                log.write(line)
                print(f'[{label}] {line.rstrip()}', flush=True)
            return process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            process.stdout.close()
