// Preload only on the isolated loopback servers used by the Bo3 tests.
const config = require(process.cwd() + '/config/config.js');
config.bindaddress = '127.0.0.1';
const startup = config.startuphook;
config.startuphook = () => {
    if (startup) startup();
    global.Config.groups[' '].forcewin = true;
};

if (process.env.P0_LOGIN_PORT) {
    // Child processes (including Showdown's verifier) inherit only the public key.
    if (!process.send) {
        const crypto = require('node:crypto');
        const {privateKey, publicKey} = crypto.generateKeyPairSync('rsa', {modulusLength: 2048});
        process.env.P0_TEST_KEY = publicKey.export({type: 'spki', format: 'pem'});
        require('node:http').createServer(async (request, response) => {
            let body = '';
            for await (const chunk of request) body += chunk;
            const fields = new URLSearchParams(body);
            const user = fields.get('name').toLowerCase();
            const [key, nonce] = fields.get('challstr').split('|');
            if (fields.get('pass') !== 'test & password' || !nonce || key !== '42') {
                return response.end(']{"actionsuccess":false}');
            }
            if (user === 'timeout') return;
            const time = Math.floor(Date.now() / 1000);
            const challenge = user === 'mismatch' ? 'incorrect' : nonce;
            const data = [challenge, user, 2, user === 'stale' ? 1 : time, 'localhost'].join(',');
            const signature = crypto.sign('sha256', Buffer.from(data), privateKey).toString('hex');
            const assertion = data + ';' + (user === 'invalid' ? '00' : signature);
            response.end(']' + JSON.stringify({assertion}));
        }).listen(Number(process.env.P0_LOGIN_PORT), '127.0.0.1');
    }
    config.loginserverpublickeyid = 42;
    config.loginserverpublickey = process.env.P0_TEST_KEY;
    config.loginserverkeyalgo = 'RSA-SHA256';
    config.nothrottle = config.noguestsecurity = config.noipchecks = false;
}
