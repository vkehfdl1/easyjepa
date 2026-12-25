import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const currentDir = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(currentDir, '..');
const enginePort = process.env.EASYJEPA_PORT || '8765';
const webPort = process.env.PORT || '5173';
const engineUrl = `http://127.0.0.1:${enginePort}/health`;

function resolveEnginePython() {
  const unixVenv = join(rootDir, 'engine', '.venv', 'bin', 'python');
  if (existsSync(unixVenv)) {
    return unixVenv;
  }
  const winVenv = join(rootDir, 'engine', '.venv', 'Scripts', 'python.exe');
  if (existsSync(winVenv)) {
    return winVenv;
  }
  return 'python3';
}

async function isEngineAlreadyHealthy() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 500);
  try {
    const response = await fetch(engineUrl, { signal: controller.signal });
    return response.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

const children = [];
let shuttingDown = false;

function shutdown(exitCode = 0) {
  if (shuttingDown) {
    return;
  }
  shuttingDown = true;

  for (const child of children) {
    if (child && !child.killed && child.exitCode === null) {
      try {
        child.kill('SIGTERM');
      } catch {
      }
    }
  }

  const forceTimer = setTimeout(() => {
    for (const child of children) {
      if (child && !child.killed && child.exitCode === null) {
        try {
          child.kill('SIGKILL');
        } catch {
        }
      }
    }
    process.exit(exitCode);
  }, 2500);
  forceTimer.unref();

  let remaining = children.filter((child) => child && child.exitCode === null).length;
  if (remaining === 0) {
    process.exit(exitCode);
    return;
  }

  for (const child of children) {
    if (child && child.exitCode === null) {
      child.once('exit', () => {
        remaining -= 1;
        if (remaining <= 0) {
          clearTimeout(forceTimer);
          process.exit(exitCode);
        }
      });
    }
  }
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));

async function main() {
  const engineServerPath = join(rootDir, 'engine', 'server.py');
  const alreadyRunning = await isEngineAlreadyHealthy();

  if (alreadyRunning) {
    process.stdout.write(`[dev] Reusing running MuJoCo + PyTorch engine at ${engineUrl}\n`);
  } else if (existsSync(engineServerPath)) {
    const pythonBin = resolveEnginePython();
    const useNice = process.platform !== 'win32';
    const command = useNice ? 'nice' : pythonBin;
    const args = useNice ? ['-n', '10', pythonBin, engineServerPath] : [engineServerPath];

    const engineProc = spawn(command, args, {
      cwd: rootDir,
      stdio: 'inherit',
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        EASYJEPA_PORT: enginePort,
      },
    });
    children.push(engineProc);

    engineProc.on('exit', (code, signal) => {
      if (!shuttingDown) {
        process.stderr.write(
          `[dev] Engine exited unexpectedly (code=${code ?? 'null'}, signal=${signal ?? 'none'})\n`,
        );
        shutdown(code ?? 1);
      }
    });
  } else {
    process.stderr.write(`[dev] Warning: ${engineServerPath} not found; starting Next.js only.\n`);
  }

  const localNext = join(
    rootDir,
    'node_modules',
    '.bin',
    process.platform === 'win32' ? 'next.cmd' : 'next',
  );
  const hasLocalNext = existsSync(localNext);
  const webCmd = hasLocalNext ? localNext : process.platform === 'win32' ? 'npx.cmd' : 'npx';
  const webArgs = hasLocalNext ? ['dev', '-p', webPort] : ['next', 'dev', '-p', webPort];

  const webProc = spawn(webCmd, webArgs, {
    cwd: rootDir,
    stdio: 'inherit',
    env: {
      ...process.env,
      PORT: webPort,
      NEXT_PUBLIC_ENGINE_URL: process.env.NEXT_PUBLIC_ENGINE_URL || `http://127.0.0.1:${enginePort}`,
    },
  });
  children.push(webProc);

  webProc.on('exit', (code, signal) => {
    if (!shuttingDown) {
      process.stderr.write(
        `[dev] Next.js exited (code=${code ?? 'null'}, signal=${signal ?? 'none'})\n`,
      );
      shutdown(code ?? 0);
    }
  });
}

main().catch((err) => {
  process.stderr.write(`[dev] Fatal startup error: ${String(err)}\n`);
  shutdown(1);
});
