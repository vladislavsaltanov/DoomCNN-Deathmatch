"""Mini Telegram status bot for DoomCNN (stdlib only, no deps).

Config (gitignored): .telegram_bot.json  {"token": "...", "chat_id": 123}
or env TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID.

CLI:
  python scripts/dm/telegram_bot.py test                 # send test message
  python scripts/dm/telegram_bot.py send "text"
  python scripts/dm/telegram_bot.py digest               # send status now
  python scripts/dm/telegram_bot.py watch [--interval 30] # daemon: new reports,
                                                         # checkpoints, cache milestones, /commands
  python scripts/dm/telegram_bot.py notify "text"        # send if configured else queue to outbox
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CFG_PATH = os.path.join(ROOT, '.telegram_bot.json')
STATE_PATH = os.path.join(ROOT, '.telegram_state.json')
OUTBOX_PATH = os.path.join(ROOT, '.telegram_outbox.jsonl')
NEXT_STEP_PATH = os.path.join(ROOT, 'reports', 'dm', 'NEXT_STEP.txt')
REPORTS_DIR = os.path.join(ROOT, 'reports', 'dm')
CACHE_SCALING = os.path.join(ROOT, 'data', 'dm_cache_scaling_fp16')
SCALING_SRC = os.path.join(ROOT, 'data', 'dm_scaling')
CACHE_MILESTONE = 300
TARGET_EPS = 3300


def load_cfg():
    tok = os.environ.get('TELEGRAM_BOT_TOKEN')
    chat = os.environ.get('TELEGRAM_CHAT_ID')
    if os.path.exists(CFG_PATH):
        try:
            c = json.load(open(CFG_PATH, encoding='utf-8'))
            tok = tok or c.get('token')
            chat = chat or c.get('chat_id')
        except Exception:
            pass
    return tok, chat


def api(method, params=None, files=None):
    tok, _ = load_cfg()
    if not tok:
        raise RuntimeError('no telegram token (.telegram_bot.json or TELEGRAM_BOT_TOKEN)')
    url = f'https://api.telegram.org/bot{tok}/{method}'
    if files:
        boundary = '----doomcnnbotboundary'
        body = b''
        for k, v in (params or {}).items():
            body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode()
        for k, path in files.items():
            fn = os.path.basename(path)
            body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\n'
                     f'Content-Type: application/octet-stream\r\n\r\n').encode()
            body += open(path, 'rb').read() + b'\r\n'
        body += f'--{boundary}--\r\n'.encode()
        req = urllib.request.Request(url, data=body,
                                     headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    else:
        data = urllib.parse.urlencode(params or {}).encode()
        req = urllib.request.Request(url, data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode('utf-8'))


def send(text, parse_mode=None):
    tok, chat = load_cfg()
    if not tok or not chat:
        raise RuntimeError('telegram token/chat_id not configured')
    params = dict(chat_id=chat, text=text[:4000], disable_web_page_preview='true')
    if parse_mode:
        params['parse_mode'] = parse_mode
    return api('sendMessage', params)


def send_document(path, caption=''):
    tok, chat = load_cfg()
    if not tok or not chat:
        raise RuntimeError('telegram token/chat_id not configured')
    return api('sendDocument', dict(chat_id=chat, caption=caption[:1000]), files={'document': path})


def next_step():
    if os.path.exists(NEXT_STEP_PATH):
        return open(NEXT_STEP_PATH, encoding='utf-8').read().strip()
    return 'см. TASK_STATE.md / research_log_dm.md'


def disk_free_gb():
    try:
        u = shutil.disk_usage('E:\\' if os.path.exists('E:\\') else ROOT)
        return round(u.free / 1024 ** 3, 1)
    except Exception:
        return None


def cache_stats():
    eps = len(glob.glob(os.path.join(CACHE_SCALING, '*', 'ep_*.npz')))
    frames = len(glob.glob(os.path.join(SCALING_SRC, '*', '*.frames.npy')))
    return eps, frames


def summarize_json(path):
    """Compact summary of a report JSON if recognizable."""
    try:
        d = json.load(open(path, encoding='utf-8'))
    except Exception:
        return ''
    if not isinstance(d, dict):
        return ''
    bits = []
    for k in ('mode', 'map', 'ckpt', 'workers'):
        if k in d and isinstance(d[k], (str, int)):
            bits.append(f'{k}={os.path.basename(str(d[k]))}')
    if isinstance(d.get('frags'), (int, float)):
        bits.append(f'frags={d["frags"]:.3f}')
    if isinstance(d.get('bad_seeds_ge30'), list):
        bits.append(f'bad30={len(d["bad_seeds_ge30"])}')
    if isinstance(d.get('val_score'), (int, float)):
        bits.append(f'val_score={d["val_score"]:.2f}')
    if isinstance(d.get('stuck_share'), (int, float)) and 'frags' not in d:
        bits.append(f'stuck={d["stuck_share"]:.3f}')
    if isinstance(d.get('escape_stats'), dict):
        bits.append('esc=' + str(d['escape_stats']))
    if isinstance(d.get('f4') or d.get('overall'), dict):
        o = d.get('overall') or {}
        if 'precision' in o:
            bits.append(f'P={o.get("precision")} R={o.get("recall")}')
    return ' '.join(bits)


def _sep():
    return '\n' + '─' * 18 + '\n'


def status_text(st=None):
    n = int((st or {}).get('range', 5))
    eps, frames = cache_stats()
    pct = round(100 * eps / TARGET_EPS) if TARGET_EPS else 0
    lines = [f'📊 СТАТУС · {time.strftime("%d.%m %H:%M")}',
             '',
             '📈 Прогресс',
             f'• Запись BC-демо: {eps}/{TARGET_EPS} эп. ({pct}%)',
             f'• В текущем батче кадров: {frames}',
             f'• Диск E: свободно {disk_free_gb()} ГБ']
    reps = sorted(glob.glob(os.path.join(REPORTS_DIR, '*.json')), key=os.path.getmtime, reverse=True)[:n]
    if reps:
        lines += ['', f'🧾 Последние отчёты ({len(reps)})']
        for p in reps:
            s = summarize_json(p)
            lines.append(f"• {time.strftime('%H:%M', time.localtime(os.path.getmtime(p)))} {os.path.basename(p)}")
            if s:
                lines.append(f'   {s}')
    lines += ['', '🎯 Следующий шаг', next_step()]
    return '\n'.join(lines)


def reports_text(n=None):
    n = int(n or 10)
    reps = sorted(glob.glob(os.path.join(REPORTS_DIR, '*.json')), key=os.path.getmtime, reverse=True)[:n]
    out = [f'📄 ПОСЛЕДНИЕ ОТЧЁТЫ ({len(reps)})', '']
    for p in reps:
        s = summarize_json(p)
        out.append(f"• {os.path.basename(p)} ({time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(p)))})")
        if s:
            out.append(f'   {s}')
    return '\n'.join(out)


def log_verdict_lines(k=3):
    """Last meaningful verdict/conclusion lines from research_log_dm.md."""
    path = os.path.join(ROOT, 'research_log_dm.md')
    if not os.path.exists(path):
        return []
    strong = ('Вердикт', 'Вывод', 'Гейт', 'FAIL', 'PASS', 'Итог', 'итог')
    weak = ('Shadow', 'oracle', 'фраги', 'cat', 'запись')
    lines = [l.strip() for l in open(path, encoding='utf-8', errors='replace').read().splitlines()
             if l.startswith('- ')]
    picked = [l for l in lines if any(k in l for k in strong)]
    if len(picked) < k:
        picked += [l for l in lines if any(k in l for k in weak)]
    out = []
    for l in picked[-k:]:
        s = l[2:].replace('**', '')
        out.append(s[:260] + ('…' if len(s) > 260 else ''))
    return out


def brief_text(st=None):
    """Краткая обстановка: мой связный пересказ из reports/dm/BRIEF.md + живая строка прогресса."""
    eps, frames = cache_stats()
    pct = round(100 * eps / TARGET_EPS) if TARGET_EPS else 0
    live = (f'\n\n⏱ Авто-прогресс\n'
            f'• {time.strftime("%d.%m %H:%M")} · запись {eps}/{TARGET_EPS} эп. ({pct}%) · '
            f'кадров в батче {frames} · диск E: {disk_free_gb()} ГБ')
    brief_path = os.path.join(REPORTS_DIR, 'BRIEF.md')
    if os.path.exists(brief_path):
        body = open(brief_path, encoding='utf-8').read().strip()
        return body[:3400] + live
    lines = [f'🧭 ОБСТАНОВКА · {time.strftime("%d.%m %H:%M")}',
             '',
             '📈 Прогресс',
             f'• Запись BC-демо: {eps}/{TARGET_EPS} эп. ({pct}%)',
             f'• Диск E: свободно {disk_free_gb()} ГБ',
             '',
             '📋 Последние выводы']
    lines += [f'• {v}' for v in log_verdict_lines(2)]
    lines += ['', '🎯 Следующий шаг', next_step(),
              '', 'Подробнее: /status (диапазон /range N), /eval (оценка), /reports N']
    return '\n'.join(lines)


def eval_text(st=None):
    """Оценка последних результатов: свежие отчёты + вердикты из лога."""
    n = int((st or {}).get('range', 5))
    reps = sorted(glob.glob(os.path.join(REPORTS_DIR, '*.json')), key=os.path.getmtime, reverse=True)[:max(3, min(n, 6))]
    out = [f'🧮 ОЦЕНКА РЕЗУЛЬТАТОВ · {time.strftime("%d.%m %H:%M")}', '']
    if reps:
        out.append(f'📄 Цифры последних отчётов ({len(reps)})')
        for p in reps:
            s = summarize_json(p)
            out.append(f'• {os.path.basename(p)}')
            if s:
                out.append(f'   {s}')
    verdicts = log_verdict_lines(4)
    if verdicts:
        out += ['', '🗒 Вердикты из журнала']
        out += ['• ' + v for v in verdicts]
    out += ['', '🎯 Следующий шаг', next_step(),
            '', 'Объём: /range N (1–20), /more, /less']
    return '\n'.join(out)


HELP_TEXT = ('🤖 КОМАНДЫ БОТА\n\n'
             '📊 /status — сводка (отчётов: /range N, по умолчанию 5)\n'
             '🧭 /brief — краткая обстановка: что идёт, хорошо/плохо, перспективы\n'
             '🧮 /eval — оценка последних результатов + вердикты журнала\n'
             '📄 /reports [N] — последние N отчётов\n'
             '🔧 /range N — диапазон отчётов (1–20); /more, /less — ±2\n'
             '🎯 /next — следующий шаг\n'
             '❓ /help — эта справка\n\n'
             'Можно писать словами: «что там», «оценка», «подробнее», «короче».')


def load_state():
    if os.path.exists(STATE_PATH):
        try:
            return json.load(open(STATE_PATH, encoding='utf-8'))
        except Exception:
            pass
    return {}


def save_state(st):
    json.dump(st, open(STATE_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def flush_outbox():
    if not os.path.exists(OUTBOX_PATH):
        return 0
    n = 0
    lines = [l for l in open(OUTBOX_PATH, encoding='utf-8').read().splitlines() if l.strip()]
    for l in lines:
        try:
            obj = json.loads(l)
            txt = obj.get('text', '') if isinstance(obj, dict) else str(obj)
        except Exception:
            txt = l
        if txt:
            send(txt)
            n += 1
    open(OUTBOX_PATH, 'w', encoding='utf-8').close()
    return n


def handle_updates(st):
    tok, chat = load_cfg()
    if not tok or not chat:
        return
    try:
        res = api('getUpdates', dict(offset=int(st.get('last_update_id', 0)) + 1, timeout=0))
    except Exception:
        return
    for upd in res.get('result', []):
        st['last_update_id'] = upd.get('update_id', st.get('last_update_id', 0))
        msg = upd.get('message') or upd.get('edited_message') or {}
        if str(msg.get('chat', {}).get('id')) != str(chat):
            continue
        text = (msg.get('text') or '').strip()
        rng = int(st.get('range', 5))
        parts = text.split()
        arg = parts[1] if len(parts) > 1 else ''
        if text.startswith('/status') or text.startswith('/stat'):
            send(status_text(st))
        elif text.startswith('/brief') or text.startswith('/situation') or text.startswith('/обст'):
            send(brief_text(st))
        elif text.startswith('/eval') or text.startswith('/results') or text.startswith('/оцен'):
            send(eval_text(st))
        elif text.startswith('/reports'):
            try:
                n = max(1, min(30, int(arg))) if arg else rng
            except ValueError:
                n = rng
            send(reports_text(n))
        elif text.startswith('/range'):
            if arg:
                try:
                    rng = max(1, min(20, int(arg)))
                    st['range'] = rng
                    send(f'Диапазон отчётов: {rng}')
                except ValueError:
                    send('Использование: /range N (1–20)')
            else:
                send(f'Текущий диапазон: {rng} (изменить: /range N)')
        elif text.startswith('/more'):
            rng = max(1, min(20, rng + 2)); st['range'] = rng
            send(f'Диапазон отчётов: {rng}')
        elif text.startswith('/less'):
            rng = max(1, min(20, rng - 2)); st['range'] = rng
            send(f'Диапазон отчётов: {rng}')
        elif text.startswith('/next'):
            send('Следующий шаг: ' + next_step())
        elif text.startswith('/help') or text.startswith('/start'):
            send(HELP_TEXT)
        elif text:
            low = text.lower()
            if any(w in low for w in ('обстанов', 'что там', 'как дела', 'статус', 'status', 'brief')):
                send(brief_text(st))
            elif any(w in low for w in ('оцен', 'результат', 'итог', 'verdict', 'eval')):
                send(eval_text(st))
            elif any(w in low for w in ('подробнее', 'больше', 'more')):
                rng = max(1, min(20, rng + 2)); st['range'] = rng
                send(f'Диапазон отчётов: {rng}\n\n' + status_text(st))
            elif any(w in low for w in ('короче', 'меньше', 'less')):
                rng = max(1, min(20, rng - 2)); st['range'] = rng
                send(f'Диапазон отчётов: {rng}\n\n' + brief_text(st))


def watch(interval):
    st = load_state()
    seen_rep = st.get('seen_reports', {})
    seen_ckpt = st.get('seen_ckpts', {})
    milestone = int(st.get('milestone', 0))
    print(f'[tg] watching every {interval}s; reports={len(seen_rep)} ckpts={len(seen_ckpt)}', flush=True)
    first = True
    while True:
        try:
            # 1) outbox
            flush_outbox()
            # 2) new/changed reports
            changed = []
            for p in glob.glob(os.path.join(REPORTS_DIR, '*.json')):
                base = os.path.basename(p)
                if base.startswith('_'):
                    continue
                m = os.path.getmtime(p)
                if seen_rep.get(base) != m:
                    seen_rep[base] = m
                    if not first:
                        changed.append(p)
            for p in sorted(changed, key=os.path.getmtime):
                s = summarize_json(p)
                msg = f'📄 НОВЫЙ ОТЧЁТ\n• {os.path.basename(p)}'
                if s:
                    msg += f'\n   {s}'
                msg += f'\n\n🎯 Следующий шаг\n{next_step()}'
                send(msg)
            # 3) new checkpoints
            ck_changed = []
            for p in glob.glob(os.path.join(ROOT, 'runs', 'dm', '*', '*.pt')):
                base = os.path.relpath(p, ROOT)
                m = os.path.getmtime(p)
                if seen_ckpt.get(base) != m:
                    seen_ckpt[base] = m
                    if not first and ('/triloop_bc_v7/' in base.replace('\\', '/') or
                                      '/triloop_ppo_cont/' in base.replace('\\', '/') or
                                      '/triloop_ppo_s1/' in base.replace('\\', '/') or
                                      '_ppo_' in base):
                        ck_changed.append(p)
            for p in ck_changed[-3:]:
                mb = round(os.path.getsize(p) / 1024 ** 2, 1)
                send(f'💾 НОВЫЙ ЧЕКПОИНТ\n• {os.path.relpath(p, ROOT)}\n   размер: {mb} МБ'
                     f'\n\n🎯 Следующий шаг\n{next_step()}')
            # 4) cache milestone
            eps, frames = cache_stats()
            cur = (eps // CACHE_MILESTONE) * CACHE_MILESTONE
            if cur > milestone and eps > 0:
                milestone = cur
                if not first:
                    pct = round(100 * eps / TARGET_EPS) if TARGET_EPS else 0
                    send(f'📈 ВЕХА ЗАПИСИ BC-ДЕМО\n• {eps}/{TARGET_EPS} эп. ({pct}%)\n'
                         f'• диск E: свободно {disk_free_gb()} ГБ\n\n🎯 Следующий шаг\n{next_step()}')
            # 5) commands
            handle_updates(st)
            first = False
            st.update(seen_reports=seen_rep, seen_ckpts=seen_ckpt, milestone=milestone)
            save_state(st)
        except Exception as e:
            print('[tg] watch error:', repr(e), flush=True)
        time.sleep(interval)


def notify(text):
    """Send now if configured; else queue into outbox for the watcher."""
    tok, chat = load_cfg()
    if tok and chat:
        try:
            send(text)
            return True
        except Exception as e:
            print('[tg] send failed, queued:', e, flush=True)
    open(OUTBOX_PATH, 'a', encoding='utf-8').write(json.dumps({'text': text}, ensure_ascii=False) + '\n')
    return False


def _utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass


def main():
    _utf8_stdout()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('test')
    p_send = sub.add_parser('send'); p_send.add_argument('text')
    p_doc = sub.add_parser('doc'); p_doc.add_argument('path'); p_doc.add_argument('--caption', default='')
    sub.add_parser('digest')
    p_w = sub.add_parser('watch'); p_w.add_argument('--interval', type=int, default=30)
    p_n = sub.add_parser('notify'); p_n.add_argument('text')
    a = ap.parse_args()
    if a.cmd == 'test':
        print(send('✅ DoomCNN бот подключён'))
    elif a.cmd == 'send':
        print(send(a.text))
    elif a.cmd == 'doc':
        print(send_document(a.path, a.caption))
    elif a.cmd == 'digest':
        print(send(status_text()))
    elif a.cmd == 'notify':
        print('sent' if notify(a.text) else 'queued')
    elif a.cmd == 'watch':
        watch(a.interval)


if __name__ == '__main__':
    main()
