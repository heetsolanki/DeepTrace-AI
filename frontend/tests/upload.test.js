import { describe, expect, it } from 'vitest'
import { prepareFile } from '../src/upload'

describe('file validation', () => {
  it.each([['image',10,'image/webp'], ['video',100,'video/mp4']])('accepts the exact %s byte limit', (mode, mib, type) => {
    const file = { type, name: 'extensionless', size: mib * 1024 ** 2 }
    expect(prepareFile(file, mode)).toBe(file)
    expect(() => prepareFile({ ...file, size: file.size + 1 }, mode)).toThrow('MiB')
  })
  it.each([['video','mp4','video/mp4'],['video','m4v','video/mp4'],['video','mov','video/quicktime'],
    ['video','avi','video/x-msvideo'],['video','mkv','video/x-matroska'],['video','webm','video/webm'],
    ['image','JPEG','image/jpeg'],['image','png','image/png']])('recovers blank MIME for %s .%s', (mode, ext, mime) => {
    const result = prepareFile(new File(['payload'], 'x.' + ext), mode)
    expect(result.type).toBe(mime)
    expect(result.size).toBe(7)
  })
  it('rejects empty, explicitly unsupported and conflicting video types', () => {
    expect(() => prepareFile(new File([], 'x.png'), 'image')).toThrow('empty')
    expect(() => prepareFile(new File(['x'], 'x.png', { type: 'text/html' }), 'image')).toThrow('supported')
    expect(() => prepareFile(new File(['x'], 'x.mov', { type: 'video/mp4' }), 'video')).toThrow('extension')
  })
})
