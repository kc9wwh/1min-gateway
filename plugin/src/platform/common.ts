/**
 * Shared constants and process runner for the per-platform service
 * registration modules.
 */

import { execFile } from "node:child_process";

export const SERVICE_NAME = "OneMinGateway";
export const LAUNCHD_LABEL = "com.oneminai.gateway";
export const SYSTEMD_UNIT = "onemin-gateway.service";

export function run(
  cmd: string,
  args: string[],
  opts?: { nothrow?: boolean },
): Promise<{ exitCode: number }> {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, { windowsHide: true }, (err) => {
      if (!err) return resolve({ exitCode: 0 });
      const code = typeof err.code === "number" ? err.code : 1;
      if (opts?.nothrow) return resolve({ exitCode: code });
      reject(err);
    });
  });
}
