// Bind legacy training workers to the same checkout as the exact runtime.
import { selectProtocol } from './select_protocol.mjs';
selectProtocol(process.env.ASH_PROTOCOL_ROOT);
