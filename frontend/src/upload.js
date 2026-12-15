export const formats = {
  image: {
    'image/jpeg': ['jpg', 'jpeg'], 'image/png': ['png'], 'image/webp': ['webp'],
  },
  video: {
    'video/mp4': ['mp4', 'm4v'], 'video/quicktime': ['mov'],
    'video/x-msvideo': ['avi'], 'video/avi': ['avi'],
    'video/webm': ['webm'], 'video/x-matroska': ['mkv'],
  },
}
export const limits = { image: 10, video: 100 }
export const formatText = { image: 'JPEG, PNG, WebP', video: 'MP4, M4V, MOV, AVI, WebM, MKV' }

export function acceptList(mode) {
  return Object.entries(formats[mode]).flatMap(([mime, exts]) => [mime, ...exts.map(ext => '.' + ext)]).join(',')
}

export function prepareFile(file, mode) {
  const allowed = formats[mode]
  const dot = file.name.lastIndexOf('.')
  const suffix = dot > 0 ? file.name.slice(dot + 1).toLowerCase() : ''
  if (!file.size) throw new Error('This file is empty. Choose another file.')
  if (file.size > limits[mode] * 1024 ** 2) throw new Error(`Choose a file of ${limits[mode]} MiB or less.`)
  let mime = file.type.split(';')[0].trim().toLowerCase()
  if (!mime || mime === 'application/octet-stream') {
    mime = Object.keys(allowed).find(type => allowed[type].includes(suffix))
  }
  if (!Object.hasOwn(allowed, mime)) throw new Error(`Choose a supported ${mode} file (${formatText[mode]}).`)
  if (mode === 'video' && suffix && !allowed[mime].includes(suffix)) {
    throw new Error('The video extension does not match its media type. Choose a supported export.')
  }
  return file.type === mime ? file : new File([file], file.name, { type: mime, lastModified: file.lastModified })
}
export function fileSize(bytes) {
  return bytes < 1024 ? `${bytes} B` : bytes < 1024 ** 2 ? `${(bytes / 1024).toFixed(1)} KiB` : `${(bytes / 1024 ** 2).toFixed(1)} MiB`
}
