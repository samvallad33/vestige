#!/usr/bin/env node

const { runBinary } = require('./run-binary');

runBinary('vestige-hook', 'vestige-hook', process.argv.slice(2));
