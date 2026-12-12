import text from "../../../docs/changelog.md?raw";
import { type Release, parse } from "./changelog";

// The release notes built into the app: the change log's releases.
export const releases: Release[] = parse(text);
