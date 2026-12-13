import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
const dir = path.dirname(fileURLToPath(import.meta.url));
const htmlPath = path.join(dir, '..', 'NeuroEvolution Lab.html');
const html = fs.readFileSync(htmlPath, 'utf8');
let passed = 0, failed = 0;
function check(name, cond) { if (cond) { passed++; console.log('PASS', name); } else { failed++; console.log('FAIL', name); } }

// Extract CORE section (pure logic, no DOM)
const m = html.match(/\/\/ === CORE START ===([\s\S]*?)\/\/ === CORE END ===/);
check('core section found in HTML', !!m);
const sandbox = {};
vm.createContext(sandbox);
vm.runInContext(m[1] + '\n;this.__api={NeuralNetwork,computeFitness,tournamentSelect,createNextGeneration,sigmoid,randn};', sandbox);
const { NeuralNetwork, computeFitness, tournamentSelect, createNextGeneration, sigmoid } = sandbox.__api;

// NN forward pass
const nn = new NeuralNetwork(5, 8, 1);
const out = nn.forward([0.5, 0.1, 0.4, -0.2, 0.31]);
check('forward returns array of length 1', Array.isArray(out) && out.length === 1);
check('forward output in (0,1) sigmoid range', out.every(v => v > 0 && v < 1 && isFinite(v)));
check('hidden activations length 8 and in range', nn.lastHidden.length === 8 && nn.lastHidden.every(v => v > 0 && v < 1));
check('forward is repeatable for same input (no NaN)', nn.forward([0,0,0,0,0]).every(v => isFinite(v)));
check('weightCount = 5*8+8+8*1+1 = 57', nn.weightCount() === 57);
check('sigmoid(0)=0.5', Math.abs(sigmoid(0) - 0.5) < 1e-9);

// Fitness
check('fitness is finite for normal inputs', isFinite(computeFitness(1000, 3)));
check('fitness rewards gates heavily', computeFitness(0, 2) > computeFitness(500, 0));
check('fitness guards non-finite inputs', computeFitness(Infinity, 1) === 0);
check('fitness never negative', computeFitness(-50, 0) >= 0);

// Copy / crossover / mutation
const a = new NeuralNetwork(5, 8, 1), b = new NeuralNetwork(5, 8, 1);
const child = NeuralNetwork.crossover(a, b);
check('crossover returns a NeuralNetwork', child instanceof NeuralNetwork);
check('crossover preserves weight count', child.weightCount() === a.weightCount());
let fromParents = true;
child.wIH.forEach((row, i) => row.forEach((w, j) => { if (w !== a.wIH[i][j] && w !== b.wIH[i][j]) fromParents = false; }));
check('crossover weights come from a parent', fromParents);
const before = JSON.stringify(a.wIH);
const mut = a.copy(); mut.mutate(1.0, 0.3);
check('mutation with rate 1 changes weights', JSON.stringify(mut.wIH) !== before);
check('mutated net still forwards sanely', mut.forward([0.2,0,0.5,0,0.3]).every(v => v > 0 && v < 1));
const copy = a.copy(); copy.wIH[0][0] += 99;
check('copy is deep (original untouched)', a.wIH[0][0] !== copy.wIH[0][0]);

// GA: next generation
const POP = 40;
const pop = Array.from({ length: POP }, () => new NeuralNetwork(5, 8, 1));
const fits = pop.map((_, i) => i * 10 + Math.random());
const next = createNextGeneration(pop, fits, 0.15);
check('next generation has correct population size', next.length === POP);
check('next generation members are NeuralNetworks', next.every(n => n instanceof NeuralNetwork));
check('next generation members forward sanely', next.every(n => n.forward([0.5,0,0.5,0,0.3]).every(v => v > 0 && v < 1)));
const sel = tournamentSelect(pop, fits, 3);
check('tournament selection returns a population member', pop.includes(sel));
// Elitism: first member(s) should equal the best genome's weights
const bestIdx = fits.indexOf(Math.max(...fits));
check('elite preserved unchanged in next gen', JSON.stringify(next[0].wIH) === JSON.stringify(pop[bestIdx].wIH));

// HTML-level checks
check('HTML has no external http references', !/https?:\/\//.test(html));
check('HTML mentions population / GA UI', html.includes('Generation') && html.includes('Speed:'));

console.log(`\n${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
