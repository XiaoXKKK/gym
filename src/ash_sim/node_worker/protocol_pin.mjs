// Identify rules from what Node actually reads, including the checkout of a
// wheel user who has no Git metadata. Windows CRLF and LF checkouts agree.
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

export const revision = 'f7d9d3bd52e32737c5d0f30c7f9346290d6df9be';
const expectedRules = '061be3cf9b986b3fc5e33165e2b7352b76d02ef37743079201b6944617f23407';

export function identifyProtocol(root) {
  const paths = [];
  function visit(dir) {
    for (const entry of readdirSync(join(root, dir), { withFileTypes: true })) {
      const name = dir + '/' + entry.name;
      if (entry.isSymbolicLink()) throw Error('Unexpected link in rules tree: ' + name);
      if (entry.isDirectory()) visit(name);
      else if (/\.(?:[cm]?js|json)$/.test(name)) paths.push(name);
    }
  }
  for (const dir of ['server', 'shared', 'data']) visit(dir);
  const hash = createHash('sha256');
  for (const name of paths.sort()) {
    const raw = readFileSync(join(root, name));
    const content = raw.includes(13) ? raw.toString('utf8').replaceAll('\r\n', '\n') : raw;
    hash.update(name + '\0').update(createHash('sha256').update(content).digest());
  }
  const rules_sha256 = hash.digest('hex');
  if (rules_sha256 !== expectedRules) {
    throw Error('Unknown Stronghold-Protocol rules or data (' + rules_sha256 +
                '). Check the shared sp/ checkout and the local Gym rules pin.');
  }
  return { revision, rules_sha256 };
}
