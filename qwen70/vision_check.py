"""Check actual vision input with two distinct in-memory PNGs, not just /health."""
import argparse
import base64
import io
import os
import re
import time

from PIL import Image

from bench import Client


def picture(colors):
    image = Image.new('RGB', (448, 448))
    for i, color in enumerate(colors):
        x, y = (i % 2) * 224, (i // 2) * 224
        image.paste(color, (x, y, x + 224, y + 224))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8081)
    args = parser.parse_args()
    client = Client(args.port, os.environ['STRATA_API_KEY'], 120)
    model = client.call('models')['data'][0]
    if 'image' not in model.get('architecture', {}).get('input_modalities', []):
        raise SystemExit('The server does not advertise image input.')
    print(model['id'], 'context:', model['context_length'])
    task = ('Identify the four colors in the attached 2 by 2 grid. '
            'Reply with exactly four color names in order: top left, top right, bottom left, bottom right.')
    for expected in (['blue','yellow','green','red'], ['green','red','blue','yellow']):
        content = [{'type':'image_url','image_url':{'url':picture(expected)}},
                   {'type':'text','text':task}]
        start = time.monotonic()
        response = client.call('chat/completions',dict(
            model=model['id'], messages=[{'role':'user','content':content}],
            max_tokens=64, temperature=0, reasoning_effort='none',
            chat_template_kwargs={'enable_thinking':False}))
        answer = response['choices'][0]['message']['content'] or ''
        actual = re.findall(r'\b(?:red|green|blue|yellow)\b',answer.lower())
        print('Expected:',expected,'read:',actual,'seconds:',round(time.monotonic()-start,2),
              'input tokens:',response['usage']['prompt_tokens'])
        if actual != expected:
            raise SystemExit('Image content check failed.')


if __name__ == '__main__':
    main()
