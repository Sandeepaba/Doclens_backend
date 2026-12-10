import 'dotenv/config';
import crypto from 'node:crypto';
import express, { NextFunction, Request, Response } from 'express';
import cors from 'cors';
import multer from 'multer';
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import path from 'node:path';
import { users, docs, chunks, ObjectId, init, ingest, answer, embed } from './lib';

const SECRET = process.env.JWT_SECRET || crypto.randomBytes(32).toString('hex');
if (!process.env.JWT_SECRET) console.warn('JWT_SECRET not set: using a random one (sessions reset on restart).');

const app = express();
app.use(cors({ origin: process.env.WEB_ORIGIN || 'http://localhost:3000' }));
app.use(express.json({ limit: '100kb' }));
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 20 * 1024 * 1024, files: 1 } });

app.get('/healthz', (_req, res) => res.json({ ok: true }));

type Req = Request & { uid: ObjectId };
const wrap = (fn: (req: Req, res: Response) => Promise<any>) => (req: Request, res: Response, next: NextFunction) => fn(req as Req, res).catch(next);

// tiny in-memory rate limiter
const hits = new Map<string, number[]>();
const limit = (key: string, max: number, ms: number) => {
  const now = Date.now(); const arr = (hits.get(key) ?? []).filter(t => now - t < ms);
  arr.push(now); hits.set(key, arr); return arr.length > max;
};
const authLimit = (req: Request, res: Response, next: NextFunction) =>
  limit('a' + req.ip, 10, 60_000) ? res.status(429).json({ error: 'Too many attempts. Wait a minute and try again.' }) : next();

const sign = (id: ObjectId) => jwt.sign({ id: String(id) }, SECRET, { expiresIn: '7d' });
async function auth(req: Request, res: Response, next: NextFunction) {
  try {
    const t = (req.headers.authorization || '').replace('Bearer ', '');
    const uid = new ObjectId((jwt.verify(t, SECRET) as any).id);
    if (!(await users.findOne({ _id: uid }, { projection: { _id: 1 } }))) throw new Error();
    (req as Req).uid = uid; next();
  } catch { res.status(401).json({ error: 'Please sign in again.' }); }
}

app.post('/api/signup', authLimit, wrap(async (req, res) => {
  const email = String(req.body.email || '').trim().toLowerCase(), pw = String(req.body.password || '');
  if (!/^\S+@\S+\.\S+$/.test(email)) return res.status(400).json({ error: 'Enter a valid email address.' });
  if (pw.length < 8) return res.status(400).json({ error: 'Password must be at least 8 characters.' });
  if (await users.findOne({ email })) return res.status(409).json({ error: 'An account with this email already exists.' });
  try {
    const { insertedId } = await users.insertOne({ email, hash: await bcrypt.hash(pw, 10) });
    res.json({ token: sign(insertedId), email });
  } catch { res.status(409).json({ error: 'An account with this email already exists.' }); }
}));

app.post('/api/login', authLimit, wrap(async (req, res) => {
  const email = String(req.body.email || '').trim().toLowerCase();
  const u = await users.findOne({ email });
  if (!u || !(await bcrypt.compare(String(req.body.password || ''), u.hash))) return res.status(401).json({ error: 'Wrong email or password.' });
  res.json({ token: sign(u._id), email });
}));

app.get('/api/docs', auth, wrap(async (req, res) => {
  const list = await docs.find({ userId: req.uid, ready: true }).sort({ createdAt: -1 }).toArray();
  res.json(list.map(d => ({ id: String(d._id), name: d.name, version: d.version, pages: d.pages })));
}));

app.post('/api/docs', auth, upload.single('file'), wrap(async (req, res) => {
  if (!req.file) return res.status(400).json({ error: 'Choose a file to upload.' });
  const name = path.basename(Buffer.from(req.file.originalname, 'latin1').toString('utf8')).slice(0, 200);
  if (!/\.(pdf|txt|md)$/i.test(name)) return res.status(400).json({ error: 'Only PDF, .txt and .md files are supported.' });
  res.json(await ingest(req.uid, name, req.file.buffer));
}));

app.delete('/api/docs/:id', auth, wrap(async (req, res) => {
  if (!ObjectId.isValid(req.params.id)) return res.status(404).json({ error: 'Document not found.' });
  const _id = new ObjectId(req.params.id);
  const r = await docs.deleteOne({ _id, userId: req.uid }); // ownership enforced in the filter
  if (!r.deletedCount) return res.status(404).json({ error: 'Document not found.' });
  await chunks.deleteMany({ docId: _id, userId: req.uid }); // text + embeddings gone
  res.json({ ok: true });
}));

app.delete('/api/account', auth, wrap(async (req, res) => {
  await chunks.deleteMany({ userId: req.uid }); await docs.deleteMany({ userId: req.uid }); await users.deleteOne({ _id: req.uid });
  res.json({ ok: true });
}));

app.post('/api/chat', auth, wrap(async (req, res) => {
  if (limit('c' + req.uid, 20, 60_000)) return res.status(429).json({ error: 'Slow down: too many questions in a minute.' });
  if (!process.env.GROQ_API_KEY) return res.status(503).json({ error: 'The server is missing GROQ_API_KEY.' });
  const q = String(req.body.question || '').trim().slice(0, 2000);
  if (!q) return res.status(400).json({ error: 'Type a question.' });
  if (!(await docs.findOne({ userId: req.uid, ready: true }))) return res.json({ answer: 'Upload a document first, then ask about it.', sources: [] });
  const history = Array.isArray(req.body.history) ? req.body.history.filter((m: any) => ['user', 'assistant'].includes(m?.role) && typeof m.text === 'string') : [];
  res.json(await answer(req.uid, q, history));
}));

app.use((err: any, _req: Request, res: Response, _next: NextFunction) => {
  if (err?.code === 'LIMIT_FILE_SIZE') return res.status(413).json({ error: 'File is larger than 20 MB.' });
  console.error(err);
  res.status(err.message?.match(/Unsupported|No text|could not be read/) ? 422 : 500).json({ error: err.message?.match(/Unsupported|No text|could not be read/) ? err.message : 'Something went wrong on our side.' });
});

const port = Number(process.env.PORT || 4000);
init().then(() => {
  app.listen(port, () => { console.log(`API on :${port}`); embed(['warm up']).then(() => console.log('Embedding model ready')); });
}).catch(e => { console.error('Cannot connect to MongoDB. Run `npm run db` or set MONGODB_URI.', e.message); process.exit(1); });
